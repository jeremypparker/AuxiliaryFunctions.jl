# Structured dynamics objects (report 18 §1.2) and their Lie-derivative kernels.
#
# The user-level objects hold exact Rational{BigInt} data in *local* state
# indices 1..n. At compile time they are converted to a kernel over the
# compile coefficient type T and monomial width B (`to_kernel`).

abstract type AbstractDynamics end

"""
    QuadraticDynamics(c, L, B)

ẋ_i = c_i + Σ_j L[i,j] x_j + Σ_{(j,k)} B_{ijk} x_j x_k, stored sparsely.

- `c`: vector of length n (or `nothing`);
- `L`: an n×n matrix (dense or sparse), a vector of `(i, j, a)` triplets, or `nothing`;
- `B`: an iterable of `(i, j, k, v)` tuples meaning ẋ_i += v·x_j·x_k.
  Duplicate (j,k)/(k,j) pairs are merged exactly at construction.

All numbers are converted exactly (floats by their binary value).
"""
struct QuadraticDynamics <: AbstractDynamics
    n::Int
    c::Vector{QQ}
    L::Vector{Vector{Tuple{Int,QQ}}}
    B::Vector{Vector{Tuple{Int,Int,QQ}}}
end

function QuadraticDynamics(c, L, B; n::Union{Nothing,Int} = nothing)
    nn = n !== nothing ? n : c !== nothing ? length(c) : size(L, 1)
    cc = c === nothing ? zeros(QQ, nn) : QQ[exact(x) for x in c]
    Lrows = [Tuple{Int,QQ}[] for _ in 1:nn]
    if L isa AbstractVector          # triplets (i, j, a)
        acc = [Dict{Int,QQ}() for _ in 1:nn]
        for (i, j, a) in L
            acc[i][j] = get(acc[i], j, zero(QQ)) + exact(a)
        end
        Lrows = [sort!([(j, a) for (j, a) in d if !iszero(a)]) for d in acc]
    elseif L !== nothing
        if L isa SparseArrays.AbstractSparseMatrix
            I, J, V = findnz(L)
            for (i, j, v) in zip(I, J, V)
                iszero(v) || push!(Lrows[i], (j, exact(v)))
            end
        else
            for i in 1:nn, j in 1:nn
                iszero(L[i, j]) || push!(Lrows[i], (j, exact(L[i, j])))
            end
        end
        foreach(r -> sort!(r; by = first), Lrows)
    end
    acc = [Dict{Tuple{Int,Int},QQ}() for _ in 1:nn]
    for (i, j, k, v) in B
        key = minmax(Int(j), Int(k))
        acc[i][key] = get(acc[i], key, zero(QQ)) + exact(v)
    end
    Brows = [sort!([(key[1], key[2], v) for (key, v) in a if !iszero(v)]) for a in acc]
    return QuadraticDynamics(nn, cc, Lrows, Brows)
end

nstates(d::QuadraticDynamics) = d.n
ntriads(d::QuadraticDynamics) = sum(length, d.B)

function component(d::QuadraticDynamics, i::Int)
    p = KP()
    iszero(d.c[i]) || addto!(p.terms, one(KMono), d.c[i])
    for (j, v) in d.L[i]
        addto!(p.terms, mono(KMono, j), v)
    end
    for (j, k, v) in d.B[i]
        addto!(p.terms, mono(KMono, j, k), v)
    end
    return p
end

"""
    PolyDynamics(f::Vector)          # components as KnownPoly in local variables
    PolyDynamics(n) do x ... end     # build from a Julia function of symbolic variables

General sparse polynomial vector field for small n. The function form calls
`f(x)` with `x` a vector of n symbolic variables, e.g.

```julia
lorenz = PolyDynamics(3) do x
    σ, ρ, β = 10, 28, 8//3
    [σ*(x[2]-x[1]), x[1]*(ρ-x[3]) - x[2], x[1]*x[2] - β*x[3]]
end
```
"""
struct PolyDynamics <: AbstractDynamics
    n::Int
    f::Vector{KP}
end
function PolyDynamics(fun::Function, n::Integer)
    x = [AuxVar(i, "x[$i]") for i in 1:n]
    comps = fun(x)
    length(comps) == n || throw(ArgumentError("dynamics function returned $(length(comps)) components, expected $n"))
    return PolyDynamics(n, KP[KnownPoly(c isa PolyLike ? c : KnownPoly(c)).p for c in comps])
end
PolyDynamics(n::Integer, fun::Function) = PolyDynamics(fun, n)
PolyDynamics(f::AbstractVector{<:Union{KnownPoly,AuxVar}}) = PolyDynamics(length(f), KP[KnownPoly(c).p for c in f])

nstates(d::PolyDynamics) = d.n
component(d::PolyDynamics, i::Int) = d.f[i]
degree(d::AbstractDynamics) = maximum(i -> degree(component(d, i)), 1:nstates(d); init = 0)

# --------------------------------------------------------------- kernels
"Compiled quadratic kernel, CSR by output component."
struct QuadKernel{T}
    n::Int
    c::Vector{T}
    Lptr::Vector{Int}; Lcol::Vector{UInt16}; Lval::Vector{T}
    Bptr::Vector{Int}; Bj::Vector{UInt16}; Bk::Vector{UInt16}; Bval::Vector{T}
end

"Compiled general polynomial kernel."
struct PolyKernel{T,B}
    n::Int
    rows::Vector{Vector{Pair{PackedMono{B},T}}}
    maxdeg::Int
end

function to_kernel(d::QuadraticDynamics, ::Type{T}, ::Type{PackedMono{B}}, offset::Int = 0) where {T,B}
    offset == 0 || error("state offset ≠ 0 not supported yet")
    d.n <= maxvar(PackedMono{B}) || throw(DegreeOverflow(d.n, maxvar(PackedMono{B})))
    c = T[convert_coeff(T, x) for x in d.c]
    Lptr = [1]; Lcol = UInt16[]; Lval = T[]
    Bptr = [1]; Bj = UInt16[]; Bk = UInt16[]; Bval = T[]
    for i in 1:d.n
        for (j, v) in d.L[i]
            push!(Lcol, j); push!(Lval, convert_coeff(T, v))
        end
        push!(Lptr, length(Lcol) + 1)
        for (j, k, v) in d.B[i]
            push!(Bj, j); push!(Bk, k); push!(Bval, convert_coeff(T, v))
        end
        push!(Bptr, length(Bval) + 1)
    end
    return QuadKernel{T}(d.n, c, Lptr, Lcol, Lval, Bptr, Bj, Bk, Bval)
end

function to_kernel(d::PolyDynamics, ::Type{T}, ::Type{PackedMono{B}}, offset::Int = 0) where {T,B}
    offset == 0 || error("state offset ≠ 0 not supported yet")
    rows = [Pair{PackedMono{B},T}[repack(PackedMono{B}, m) => convert_coeff(T, c) for (m, c) in sortedterms(f)] for f in d.f]
    return PolyKernel{T,B}(d.n, rows, degree(d))
end

kernel_degree(K::QuadKernel) = 2
kernel_degree(K::PolyKernel) = K.maxdeg

"""
    lie_mono!(acc, K, m, coef, w)

acc += coef · L_f(x^m) = coef · Σ_i ∂_i(x^m) f_i(x), for the state variables 1..K.n.
"""
function lie_mono!(acc::Dict{PackedMono{B},T}, K::QuadKernel{T}, m::PackedMono{B}, coef::T, w::MonoWork) where {T,B}
    d = unpack!(w.b1, m)
    d == 0 && return acc
    _checkdeg(PackedMono{B}, d + 1)
    s = 1
    @inbounds while s <= d
        i = Int(w.b1[s])
        i > K.n && break
        e = 1
        while s + e <= d && w.b1[s+e] == w.b1[s]
            e += 1
        end
        # r = m / x_i  (remove one copy of slot s)
        k = 0
        for t in 1:d
            t == s && continue
            k += 1; w.b2[k] = w.b1[t]
        end
        ce = coef * convert(T, e)
        iszero(K.c[i]) || addto!(acc, pack(PackedMono{B}, w.b2, k), ce * K.c[i])
        for q in K.Lptr[i]:K.Lptr[i+1]-1
            kk = insert_sorted!(w.b3, w.b2, k, K.Lcol[q])
            addto!(acc, pack(PackedMono{B}, w.b3, kk), ce * K.Lval[q])
        end
        for q in K.Bptr[i]:K.Bptr[i+1]-1
            k1 = insert_sorted!(w.b3, w.b2, k, K.Bj[q])
            k2 = insert_sorted!(w.b4, w.b3, k1, K.Bk[q])
            addto!(acc, pack(PackedMono{B}, w.b4, k2), ce * K.Bval[q])
        end
        s += e
    end
    return acc
end

function lie_mono!(acc::Dict{PackedMono{B},T}, K::PolyKernel{T,B}, m::PackedMono{B}, coef::T, w::MonoWork) where {T,B}
    d = unpack!(w.b1, m)
    d == 0 && return acc
    _checkdeg(PackedMono{B}, d - 1 + K.maxdeg)
    w2 = MonoWork()
    buf = copy(w.b1)
    s = 1
    while s <= d
        i = Int(buf[s])
        i > K.n && break
        e = 1
        while s + e <= d && buf[s+e] == buf[s]
            e += 1
        end
        k = 0
        for t in 1:d
            t == s && continue
            k += 1; w.b2[k] = buf[t]
        end
        r = pack(PackedMono{B}, w.b2, k)
        ce = coef * convert(T, e)
        for (g, c) in K.rows[i]
            addto!(acc, monomul(r, g, w2), ce * c)
        end
        s += e
    end
    return acc
end

"acc += coef · ∂/∂x_v (x^m)."
function diff_mono!(acc::Dict{PackedMono{B},T}, v::Int, m::PackedMono{B}, coef::T, w::MonoWork) where {T,B}
    d = unpack!(w.b1, m)
    e = 0; pos = 0
    for s in 1:d
        if w.b1[s] == v
            e += 1; pos = s
        end
    end
    e == 0 && return acc
    k = 0
    for t in 1:d
        t == pos && continue
        k += 1; w.b2[k] = w.b1[t]
    end
    addto!(acc, pack(PackedMono{B}, w.b2, k), coef * convert(T, e))
    return acc
end

"acc += coef · x^m with x_v := val."
function subst_mono!(acc::Dict{PackedMono{B},T}, v::Int, val::T, m::PackedMono{B}, coef::T, w::MonoWork) where {T,B}
    d = unpack!(w.b1, m)
    e = 0; k = 0
    for s in 1:d
        if w.b1[s] == v
            e += 1
        else
            k += 1; w.b2[k] = w.b1[s]
        end
    end
    c = e == 0 ? coef : coef * val^e
    addto!(acc, pack(PackedMono{B}, w.b2, k), c)
    return acc
end
