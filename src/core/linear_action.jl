"""
    LinearAction(A)

Declare an invertible linear substitution `x ↦ A*x` on the first `size(A, 1)`
model variables. Later variables are fixed. Matrix entries must be integers
or rationals. Use exact coordinates for rotations with irrational entries.

Use with [`symmetry!`](@ref), including alongside `SignedPerm` generators.
The generated group must be finite and have at most 1024 elements.
"""
struct LinearAction
    matrix::Matrix{QQ}
    function LinearAction(A::AbstractMatrix)
        n, m = size(A)
        n == m && n > 0 || throw(ArgumentError("LinearAction requires a nonempty square matrix"))
        all(x -> x isa Integer || x isa Rational, A) ||
            throw(ArgumentError("LinearAction requires exact integer or rational entries"))
        M = Matrix{QQ}(A)
        iszero(det(M)) && throw(ArgumentError("LinearAction requires an invertible matrix"))
        return new(M)
    end
end

const SymmetryGenerator = Union{SignedPerm,LinearAction}
has_linear_action(gens) = any(g -> g isa LinearAction, gens)

action_edges(g::SignedPerm) = enumerate(g.perm)
action_edges(g::LinearAction) = action_edges(g.matrix)
action_edges(A::AbstractMatrix) = (Tuple(i) for i in findall(!iszero, A))

function action_components(gens, n::Int)
    parent = collect(1:n)
    root(i) = parent[i] == i ? i : (parent[i] = root(parent[i]))
    for g in gens, (i, j) in action_edges(g)
        max(i, j) <= n || continue
        parent[root(i)] = root(j)
    end
    groups = Dict{Int,Vector{Int}}()
    for i in 1:n
        push!(get!(() -> Int[], groups, root(i)), i)
    end
    return values(groups)
end

function _action_matrix(g::SymmetryGenerator, n::Int)
    k = g isa SignedPerm ? length(g.perm) : size(g.matrix, 1)
    k <= n || throw(ArgumentError("symmetry generator acts on $k variables, but the model has $n"))
    A = Matrix{QQ}(I, n, n)
    if g isa SignedPerm
        A[1:k, 1:k] .= 0
        for (i, j) in enumerate(g.perm)
            A[i, j] = g.sign[i]
        end
    else
        A[1:k, 1:k] .= g.matrix
    end
    return A
end

_fixes_coordinate(A, i) = all(j -> A[i, j] == A[j, i] == (i == j), axes(A, 1))

struct LinearGroup
    matrices::Vector{Matrix{QQ}}
    generators::Vector{Int}
    conjugacy::Vector{Int}
    components::Vector{Int}
    dihedral3::Union{Nothing,NTuple{3,Int}} # rotation, inverse rotation, reflection
end

function _component_labels(gens, n)
    labels = zeros(Int, n)
    for (k, vs) in enumerate(action_components(gens, n))
        labels[vs] .= k
    end
    return labels
end

order(G::LinearGroup) = length(G.matrices)

function LinearGroup(gens; nvars::Int, maxorder::Int = 1024)
    generators = [_action_matrix(g, nvars) for g in gens]
    id = Matrix{QQ}(I, nvars, nvars)
    matrices = [id]
    index = Dict(id => 1)
    for A in matrices, G in generators
        B = G * A
        if !haskey(index, B)
            length(matrices) < maxorder ||
                throw(ArgumentError("linear symmetry group exceeds order $maxorder; check that the generators define a small finite group"))
            push!(matrices, B)
            index[B] = length(matrices)
        end
    end
    inverses = inv.(generators)
    classes = zeros(Int, length(matrices))
    for i in eachindex(matrices)
        classes[i] != 0 && continue
        classes[i] = i
        queue = [i]
        for j in queue, (G, Gi) in zip(generators, inverses)
            k = index[G * matrices[j] * Gi]
            classes[k] != 0 && continue
            classes[k] = i
            push!(queue, k)
        end
    end
    dihedral3 = if length(matrices) == 6 && length(unique(classes)) == 3
        reflections = [k for k in 2:6 if matrices[k]^2 == id]
        # Prefer a reflection diagonal in the supplied coordinates.
        s = argmin(k -> !isdiag(matrices[k]), reflections)
        r = first(k for k in 2:6 if !(k in reflections))
        (r, index[matrices[r]^2], s)
    end
    return LinearGroup(matrices, [index[G] for G in generators], classes,
        _component_labels(generators, nvars), dihedral3)
end

"Exact substitution with memoised sparse monomial images on independent variable sets."
struct MonoSubstitution{T,B}
    variables::Vector{SPoly{T,B}}
    cache::Dict{PackedMono{B},SPoly{T,B}}
    components::Vector{Int}
    diagonal::Union{Nothing,Vector{T}}
    work::MonoWork
end
function MonoSubstitution(A::AbstractMatrix, ::Type{SPoly{T,B}}, components = _component_labels((A,), size(A, 1))) where {T,B}
    vars = [SPoly{T,B}(Dict(mono(PackedMono{B}, j) => convert(T, A[i, j])
              for j in axes(A, 2) if !iszero(A[i, j]))) for i in axes(A, 1)]
    return MonoSubstitution(vars, Dict{PackedMono{B},SPoly{T,B}}(), components,
        isdiag(A) ? T[A[i, i] for i in axes(A, 1)] : nothing, MonoWork())
end
MonoSubstitution(g::LinearAction, P::Type{<:SPoly}) = MonoSubstitution(g.matrix, P)

function _diagonal_coefficient(diag::Vector{T}, m::PackedMono{B}) where {T,B}
    c = one(T)
    bits = m.bits
    while bits != 0
        i = Int(bits & slotmask(PackedMono{B}))
        i <= length(diag) && (c *= diag[i])
        bits >>= B
    end
    return c
end

function act(s::MonoSubstitution{T,B}, m::PackedMono{B}) where {T,B}
    M = PackedMono{B}
    return get!(s.cache, m) do
        isconstant(m) && return SPoly{T,B}(one(T))
        s.diagonal === nothing || return SPoly{T,B}(m, _diagonal_coefficient(s.diagonal, m))
        i = Int(m.bits & slotmask(M))
        component = get(s.components, i, 0)
        # Factor the monomial by the connected components of the action.
        # For a single component, extend a cached image by one linear factor.
        a = b = UInt128(0)
        da = db = 0
        bits = m.bits
        while bits != 0
            v = Int(bits & slotmask(M))
            if get(s.components, v, 0) == component
                a |= UInt128(v) << (B * da)
                da += 1
            else
                b |= UInt128(v) << (B * db)
                db += 1
            end
            bits >>= B
        end
        if b != 0
            return mul!(SPoly{T,B}(), act(s, M(a)), act(s, M(b)), one(T), s.work)
        end
        component == 0 && return SPoly{T,B}(m, one(T))
        return mul!(SPoly{T,B}(), act(s, M(m.bits >> B)), s.variables[i], one(T), s.work)
    end
end

function act(s::MonoSubstitution{T,B}, p::SPoly{T,B}) where {T,B}
    r = SPoly{T,B}()
    for (m, c) in p
        add!(r, act(s, m), c)
    end
    return r
end
act(g::LinearAction, p::SPoly) = act(MonoSubstitution(g, typeof(p)), p)
is_invariant(g::LinearAction, p::SPoly) = act(g, p) == p

struct LinearReynolds{T,B}
    actions::Vector{MonoSubstitution{T,B}}
    cache::Dict{PackedMono{B},SPoly{T,B}}
    dihedral3::Union{Nothing,NTuple{3,Int}}
end
LinearReynolds(G::LinearGroup, P::Type{SPoly{T,B}}) where {T,B} =
    LinearReynolds([MonoSubstitution(A, P, G.components) for A in G.matrices],
        Dict{PackedMono{B},P}(), G.dihedral3)

function _reflection_odd(diag, m::PackedMono{B}) where {B}
    odd = false
    bits = m.bits
    while bits != 0
        i = Int(bits & slotmask(PackedMono{B}))
        odd ⊻= i <= length(diag) && signbit(diag[i])
        bits >>= B
    end
    return odd
end

function reynolds(R::LinearReynolds{T,B}, m::PackedMono{B}) where {T,B}
    return get!(R.cache, m) do
        out = SPoly{T,B}()
        if R.dihedral3 !== nothing
            r, _, s = R.dihedral3
            diag = R.actions[s].diagonal
            if diag !== nothing
                # (I+s)(I+r+r⁻¹)/6. A reflection-odd input maps to zero,
                # and only the reflection-even output entries survive.
                _reflection_odd(diag, m) && return out
                w = inv(convert(T, 3))
                addto!(out, m, w)
                # srs = r⁻¹, so r and r⁻¹ have the same even-to-even entries.
                two_w = w + w
                for (mm, c) in act(R.actions[r], m)
                    _reflection_odd(diag, mm) || addto!(out, mm, two_w * c)
                end
                return out
            end
        end
        w = inv(convert(T, length(R.actions)))
        for action in R.actions
            add!(out, act(action, m), w)
        end
        return out
    end
end
function reynolds(R::LinearReynolds{T,B}, p::SPoly{T,B}) where {T,B}
    r = SPoly{T,B}()
    for (m, c) in p
        add!(r, reynolds(R, m), c)
    end
    return r
end

function equivariant(K, G::LinearGroup, ::Type{T}, ::Type{PackedMono{B}}) where {T,B}
    w = MonoWork()
    op = LieKernel(K)
    for k in G.generators
        s = MonoSubstitution(G.matrices[k], SPoly{T,B}, G.components)
        for i in eachindex(s.variables)
            xi = SPoly{T,B}(mono(PackedMono{B}, i), one(T))
            act(s, apply_op(op, xi, w)) == apply_op(op, s.variables[i], w) || return false
        end
    end
    return true
end

"Add a polynomial to an exact echelon basis and return its new pivot, if any."
function polynomial_pivot!(pivots::Dict{PackedMono{B},SPoly{T,B}}, p::SPoly{T,B}) where {T,B}
    iszero(p) && return nothing
    r = copy(p)
    while !iszero(r)
        m = minimum(keys(r.terms))
        c = r[m]
        previous = get(pivots, m, nothing)
        if previous === nothing
            pivots[m] = isone(c) ? r : inv(c) * r
            return m
        end
        delete!(r.terms, m)
        for (mm, cc) in previous
            mm == m || addto!(r, mm, -c * cc)
        end
    end
    return nothing
end
