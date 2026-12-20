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
action_edges(g::LinearAction) = (Tuple(i) for i in findall(!iszero, g.matrix))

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
    return LinearGroup(matrices, [index[G] for G in generators], classes)
end

"Exact substitution with memoised monomial images."
struct MonoSubstitution{T,B}
    variables::Vector{SPoly{T,B}}
    cache::Dict{PackedMono{B},SPoly{T,B}}
end
function MonoSubstitution(A::AbstractMatrix, ::Type{SPoly{T,B}}) where {T,B}
    vars = [SPoly{T,B}(Dict(mono(PackedMono{B}, j) => convert(T, A[i, j])
              for j in axes(A, 2) if !iszero(A[i, j]))) for i in axes(A, 1)]
    return MonoSubstitution(vars, Dict{PackedMono{B},SPoly{T,B}}())
end
MonoSubstitution(g::LinearAction, P::Type{<:SPoly}) = MonoSubstitution(g.matrix, P)

function act(s::MonoSubstitution{T,B}, m::PackedMono{B}) where {T,B}
    return get!(s.cache, m) do
        r = SPoly{T,B}(one(T))
        for i in indices(m)
            x = i <= length(s.variables) ? s.variables[i] : SPoly{T,B}(mono(PackedMono{B}, i), one(T))
            r = r * x
        end
        r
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
end
LinearReynolds(G::LinearGroup, P::Type{SPoly{T,B}}) where {T,B} =
    LinearReynolds([MonoSubstitution(A, P) for A in G.matrices], Dict{PackedMono{B},P}())

function reynolds(R::LinearReynolds{T,B}, m::PackedMono{B}) where {T,B}
    return get!(R.cache, m) do
        r = SPoly{T,B}()
        w = inv(convert(T, length(R.actions)))
        for action in R.actions
            add!(r, act(action, m), w)
        end
        r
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
        s = MonoSubstitution(G.matrices[k], SPoly{T,B})
        for i in eachindex(s.variables)
            xi = SPoly{T,B}(mono(PackedMono{B}, i), one(T))
            act(s, apply_op(op, xi, w)) == apply_op(op, s.variables[i], w) || return false
        end
    end
    return true
end

"Add a polynomial to an exact echelon basis and return its new pivot, if any."
function polynomial_pivot!(pivots::Dict{PackedMono{B},SPoly{T,B}}, p::SPoly{T,B}) where {T,B}
    r = copy(p)
    while !iszero(r)
        m = minimum(keys(r.terms))
        c = r[m]
        previous = get(pivots, m, nothing)
        if previous === nothing
            pivots[m] = inv(c) * r
            return m
        end
        add!(r, previous, -c)
    end
    return nothing
end
