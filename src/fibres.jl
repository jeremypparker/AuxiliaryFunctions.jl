# Fibres (toolchain_design §2, report 17 §1, report 14 §1).
#
# A fibre group is a block of extra variables carried along by the state flow
# through a linear cocycle A(x):
#
#   Tangent(x)                         ẇ = Df(x)·w                (linear fibre)
#   Compound(x, k)                     ż = Df^[k](x)·z            (k-th additive compound)
#   Compound(x, k), ProjectiveSphere() ż = A z − (zᵀA z) z         (projected field on |z| = 1)
#
# The fibre variables come after the state variables (and before time). `Lie`
# differentiates along the augmented field (`lie_dynamics`). On a projective
# fibre the field is the projection onto the unit sphere written polynomially:
# it agrees with the true projected field A z − (zᵀAz/q) z wherever q = |z|² = 1,
# which is the only place a condition on `fibre_domain(z)` is imposed. Hence
#
#   growth(z) = zᵀA(x)z            (= the Rayleigh quotient zᵀAz/q on the sphere)
#   V / q(z)^r                      (= V on the sphere; marks degree-0 homogeneity)
#
# and the Homogenise pass turns "p ≥ 0 on Ω × S^{m−1}" into the equivalent
# homogeneous biform "Σ_j p_j q^{(D−j)/2} ≥ 0 on Ω × R^m", which removes the
# sphere multiplier exactly. For V = P/q^r with P z-homogeneous of degree 2r this
# is R = B q^{r+1} − a q^r − q·DP + 2r·a·P of report 14 §1.

abstract type FibreKind end

"`Tangent(x)`: linear fibre w with ẇ = Df(x)·w (the first variational equation)."
struct Tangent <: FibreKind
    x::Vector{AuxVar}
end

"`Compound(x, k)` constructs a fibre on the kth exterior power. Its generator is the kth additive compound of the Jacobian, and its dimension is `binomial(length(x), k)`."
struct Compound <: FibreKind
    x::Vector{AuxVar}
    k::Int
end

"Fibre domain: the unit sphere |z| = 1 (projective fibre with the projected field)."
struct ProjectiveSphere end

struct FibreSpec
    name::Symbol
    projective::Bool
    k::Int
    states::Vector{Int}          # base state variable indices
    vars::Vector{Int}            # fibre variable indices
    subsets::Vector{Vector{Int}} # k-subsets (positions in `states`) labelling the fibre coordinates
    A::Matrix{KnownPoly}         # cocycle generator, polynomial in the state variables
end

fibres(p::AuxProblem) = get(p.options, :fibres, FibreSpec[])::Vector{FibreSpec}

"The fibre group containing the given fibre variables."
function fibre_spec(p::AuxProblem, z::AbstractVector{AuxVar})
    for s in fibres(p)
        z[1].index in s.vars && return s
    end
    throw(ArgumentError("$(z[1]) is not a fibre variable"))
end
fibre_spec(m::JuMP.AbstractModel, z) = fibre_spec(aux(m), z)

# ------------------------------------------------------------------ algebra
"∂p/∂x_v for a known polynomial."
function _pderiv(p::KP, v::Int)
    out = KP()
    for (m, c) in p.terms
        idx = indices(m)
        e = count(==(v), idx)
        e == 0 && continue
        deleteat!(idx, findfirst(==(v), idx))
        addto!(out.terms, mono(KMono, idx), c * e)
    end
    return out
end

function _ksubsets(n::Int, k::Int)
    k == 0 && return [Int[]]
    out = Vector{Int}[]
    for s in _ksubsets(n, k - 1), j in (isempty(s) ? 1 : s[end] + 1):n
        push!(out, [s; j])
    end
    return out
end

"""
    additive_compound(J, k) -> (A, subsets)

k-th additive compound of the square matrix J (entries KnownPoly), in the basis
e_I = e_{i1}∧…∧e_{ik} of lexicographically ordered k-subsets:
A e_J = Σ_r e_{j1}∧…∧(J e_{jr})∧…∧e_{jk}. Each column has at most
1 + k(n−k) nonzeros (report 14 §1).
"""
function additive_compound(J::AbstractMatrix{KnownPoly}, k::Int)
    n = size(J, 1)
    S = _ksubsets(n, k)
    pos = Dict(s => i for (i, s) in enumerate(S))
    m = length(S)
    A = fill(KnownPoly(0), m, m)
    for (b, I) in enumerate(S)
        A[b, b] = KnownPoly(sum((J[i, i].p for i in I); init = KP()))
        for (r, j) in enumerate(I), i in 1:n
            i in I && continue
            iszero(J[i, j]) && continue
            Inew = sort!([I[1:r-1]; i; I[r+1:end]])
            a = pos[Inew]
            s = isodd(r + findfirst(==(i), Inew)) ? -1 : 1
            A[a, b] = A[a, b] + s * J[i, j]
        end
    end
    return A, S
end

"(A, subsets, k): the cocycle generator of a fibre kind given the Jacobian J (`Subbundle`: shifted.jl)."
function fibre_cocycle(kind::Union{Tangent,Compound}, J::AbstractMatrix{KnownPoly})
    k = kind isa Compound ? kind.k : 1
    1 <= k <= size(J, 1) || throw(ArgumentError("compound order k = $k out of range"))
    A, S = k == 1 ? (J, [[i] for i in 1:size(J, 1)]) : additive_compound(J, k)
    return A, S, k
end

function _jacobian(dyn::AbstractDynamics, states::Vector{Int})
    return [KnownPoly(_pderiv(component(dyn, i), j)) for i in states, j in states]
end

# ------------------------------------------------------------------ declaration
"""
    fibre!(m, kind; domain = nothing, name = :z)

Declare a fibre group carried by the state flow and return its variables as
a vector-like object. Use `Tangent(x)` for tangent dynamics or `Compound(x, k)`
for the kth exterior power. Call after `state!` and before `time!`. With
`domain = ProjectiveSphere()`, `Lie` uses the projected field and the domain
for a condition is `Ω × fibre_domain(z)`.
"""
function fibre!(m, kind::FibreKind; domain = nothing, name::Symbol = :z)
    p = aux(m)
    _check_open(p)
    p.dynamics === nothing && throw(ArgumentError("call state! before fibre!"))
    p.tvar == 0 || throw(ArgumentError("declare fibres before time!"))
    states = [v.index for v in kind.x]
    all(i -> 1 <= i <= p.nstates, states) || throw(ArgumentError("fibre base variables must be state variables"))
    J = _jacobian(p.dynamics, states)
    A, S, k = fibre_cocycle(kind, J)
    projective = domain isa ProjectiveSphere
    domain === nothing || projective || throw(ArgumentError("unknown fibre domain $domain"))
    vs = add_variables!(p, size(A, 1), name)
    spec = FibreSpec(name, projective, k, states, [v.index for v in vs], S, A)
    push!(get!(() -> FibreSpec[], p.options, :fibres), spec)
    return FibreVars(vs, spec)
end

"`@fibre m z = Compound(x, k) domain = ProjectiveSphere()` or `@fibre m w = Tangent(x)`."
macro fibre(m, ex, args...)
    (ex isa Expr && ex.head === :(=)) || error("@fibre m z = Kind(...) [domain = D]")
    z, kind = ex.args
    kws = Any[Expr(:kw, :name, QuoteNode(z))]
    for a in args
        (a isa Expr && a.head in (:(=), :kw)) || error("@fibre: unexpected argument $a")
        push!(kws, Expr(:kw, a.args[1], esc(a.args[2])))
    end
    return :($(esc(z)) = fibre!($(esc(m)), $(esc(kind)); $(kws...)))
end

"q(z) = |z|² for fibre variables; `q(z)^r` divides an ansatz (`A / q(z)^r`)."
struct FibreNorm
    vars::Vector{Int}
    power::Int
end
"Return the squared fibre norm as an ansatz denominator. Use `A / q(z)^r` for an ansatz homogeneous of degree `2r` in `z` on the projective sphere."
q(z::AbstractVector{AuxVar}) = FibreNorm([v.index for v in z], 1)
Base.:^(n::FibreNorm, r::Integer) = FibreNorm(n.vars, n.power * r)
KnownPoly(n::FibreNorm) = KnownPoly(sum((KP(mono(KMono, v, v), one(QQ)) for v in n.vars); init = KP())^n.power)

"""
    growth(z) -> KnownPoly

The growth rate zᵀA(x)z/|z|² of a projective fibre, written as zᵀA(x)z (they
agree on the sphere where conditions on `fibre_domain(z)` live). For
`Compound(x, k)` it is the instantaneous growth of k-volumes. Bounding its
long-time average over all fibre directions bounds the sum of the top k
Lyapunov exponents.
"""
function growth(z::AbstractVector{<:AuxVar})
    z isa FibreVars || throw(ArgumentError("growth(z): z must be the fibre variables returned by fibre!"))
    s = z.spec
    s.projective || throw(ArgumentError("growth(z) needs a projective fibre (domain = ProjectiveSphere())"))
    return _quadform(s)
end
function _quadform(s::FibreSpec)
    acc = KP()
    for (a, i) in enumerate(s.vars), (b, j) in enumerate(s.vars)
        iszero(s.A[a, b]) && continue
        add!(acc, KP(mono(KMono, i, j), one(QQ)) * s.A[a, b].p)
    end
    return KnownPoly(acc)
end

"Fibre variables returned by `fibre!`: a vector of `AuxVar`s that remembers its fibre group."
struct FibreVars <: AbstractVector{AuxVar}
    vars::Vector{AuxVar}
    spec::FibreSpec
end
Base.size(z::FibreVars) = size(z.vars)
Base.getindex(z::FibreVars, i::Int) = z.vars[i]

"Fibre domain: the unit sphere of the fibre (`Ω × fibre_domain(z)`)."
struct FibreDomain
    vars::Vector{Int}
end
"Return the unit-sphere domain of the fibre variables `z`. Combine with a state set as `S × fibre_domain(z)` using `×` from LinearAlgebra."
fibre_domain(z::AbstractVector{AuxVar}) = FibreDomain([v.index for v in z])
_sphere_eq(F::FibreDomain) = KnownPoly(1) - KnownPoly(FibreNorm(F.vars, 1))
LinearAlgebra.cross(S::BasicSet, F::FibreDomain) = BasicSet(copy(S.ineqs), [S.eqs; _sphere_eq(F)])
LinearAlgebra.cross(::FreeSet, F::FibreDomain) = BasicSet(KnownPoly[], [_sphere_eq(F)])
LinearAlgebra.cross(S::ProductSet, F::FibreDomain) = ProductSet(S.interval, S.set × F)

"""
The field `Lie` differentiates along: the state dynamics, extended by every
declared fibre (projected on projective fibres). Without fibres this is the
state dynamics itself.
"""
function lie_dynamics(p::AuxProblem)
    fs = fibres(p)
    isempty(fs) && return p.dynamics
    n = maximum(maximum(s.vars) for s in fs)
    comps = [i <= p.nstates ? copy(component(p.dynamics, i)) : KP() for i in 1:n]
    for s in fs
        a = s.projective ? _quadform(s).p : KP()
        for (r, i) in enumerate(s.vars)
            acc = KP()
            for (c, j) in enumerate(s.vars)
                iszero(s.A[r, c]) && continue
                add!(acc, s.A[r, c].p * KP(mono(KMono, j), one(QQ)))
            end
            s.projective && add!(acc, a * KP(mono(KMono, i), one(QQ)), -one(QQ))
            comps[i] = acc
        end
    end
    return PolyDynamics(n, comps)
end

"Extra packed-monomial degree to reserve for fibre homogenisation."
fibre_degree_slack(p::AuxProblem) = any(s -> s.projective, fibres(p)) ? 2 : 0

# ------------------------------------------------------------------ ansätze
"`Homogeneous(z, d)`: all monomials of degree exactly d in z."
Homogeneous(z::AbstractVector{AuxVar}, d::Integer) = Poly(z; deg = [d])
"`Even(z; deg)`: all monomials of even degree ≤ deg in z."
Even(z::AbstractVector{AuxVar}; deg::Integer) = Poly(z; deg = 0:2:deg)

"`A / q(z)^r`: the ansatz elements divided by |z|^{2r}; each must be z-homogeneous of degree 2r."
struct DivQAnsatz <: Ansatz
    a::Ansatz
    vars::Vector{Int}
    r::Int
end
Base.:/(a::Ansatz, n::FibreNorm) = DivQAnsatz(a, n.vars, n.power)
ansatz_degree(a::DivQAnsatz) = ansatz_degree(a.a)
ansatz_length(a::DivQAnsatz) = ansatz_length(a.a)

function _elements!(atoms, index, a::DivQAnsatz, ::Type{T}, M, interval) where {T}
    els = _elements!(atoms, index, a.a, T, M, interval)
    zs = Set(a.vars)
    for el in els
        p = atoms[el[1]]
        for j in 2:length(el)
            p = p * atoms[el[j]]
        end
        for (m, _) in p.terms
            count(in(zs), indices(m)) == 2a.r ||
                throw(ArgumentError("ansatz / q(z)^$(a.r): element is not z-homogeneous of degree $(2a.r)"))
        end
    end
    return els
end

# ------------------------------------------------------------------ forcing
"""
    Forced(n, ω) do x, s, c ... end -> PolyDynamics

Autonomous extension of a periodically forced system ẋ = f(x, sin ωt, cos ωt):
states (x[1:n], s, c) with ṡ = ω c, ċ = −ω s. Pair with `forcing_circle(x)`
(s² + c² = 1), which the IdealReduce pass handles by normal forms.
"""
function Forced(fun::Function, n::Integer, ω)
    y = [AuxVar(i, "x[$i]") for i in 1:n+2]
    comps = fun(y[1:n], y[n+1], y[n+2])
    length(comps) == n || throw(ArgumentError("forced dynamics returned $(length(comps)) components, expected $n"))
    f = KP[KnownPoly(c isa PolyLike ? c : KnownPoly(c)).p for c in comps]
    push!(f, (exact(ω) * KnownPoly(y[n+2])).p)
    push!(f, (-exact(ω) * KnownPoly(y[n+1])).p)
    return PolyDynamics(n + 2, f)
end
Forced(n::Integer, ω, fun::Function) = Forced(fun, n, ω)

"The forcing circle {s² + c² = 1} on the last two state variables of a `Forced` system."
forcing_circle(x::AbstractVector{AuxVar}) = BasicSet(KnownPoly[], [x[end-1]^2 + x[end]^2 - 1])
