# Symmetry passes.
#
# CheckSymmetry: exact verification that every declared signed permutation
# leaves every reduced column, localiser and equality invariant. (The ansatz
# was already Reynolds-averaged at build time; this check is what makes that
# averaging valid: dynamics equivariant, sets/objective data invariant.)
#
# SignBlocks: for each condition, the group of sign changes s ∈ Z₂ⁿ fixing
# every monomial of the support and of the localisers is computed exactly over
# GF(2). Every Gram block is split by the character (parity class modulo the
# support's parity span) of its basis monomials. Exact (Reynolds + Schur).

"Check that the model's reduced coefficient columns and domain generators respect the declared symmetries."
struct CheckSymmetry <: AbstractPass end

_poly_invariant(g, p::SPoly) = is_invariant(g, p)
_poly_invariant(s::MonoSubstitution, p::SPoly) = act(s, p) == p

function _columns_invariant(g, c::ConditionIR)
    A1 = param_matrix(c)
    return _columns_invariant(g, c, c.A) && (A1 === nothing || _columns_invariant(g, c, A1))
end
function _columns_invariant(g::SignedPerm, c::ConditionIR{T,B}, A::SparseMatrixCSC) where {T,B}
    rowid = Dict(m => i for (i, m) in enumerate(c.monos))
    rv = rowvals(A); nzv = nonzeros(A)
    for j in 1:size(A, 2)
        rng = nzrange(A, j)
        isempty(rng) && continue
        col = Dict{Int,T}(rv[k] => nzv[k] for k in rng)
        for (r, v) in col
            s, m2 = act(g, c.monos[r])
            r2 = get(rowid, m2, 0)
            r2 == 0 && return false
            get(col, r2, zero(T)) == (s == 1 ? v : -v) || return false
        end
    end
    return true
end

_columns_invariant(g::LinearAction, c::ConditionIR{T,B}, A::SparseMatrixCSC) where {T,B} =
    _columns_invariant(MonoSubstitution(g, SPoly{T,B}), c, A)

function _columns_invariant(action::MonoSubstitution{T,B}, c::ConditionIR{T,B}, A::SparseMatrixCSC) where {T,B}
    for j in axes(A, 2)
        col = SPoly{T,B}(Dict(c.monos[rowvals(A)[k]] => nonzeros(A)[k] for k in nzrange(A, j)))
        act(action, col) == col || return false
    end
    return true
end

function run_pass!(p::CheckSymmetry, ir::ProblemIR)
    @_timed_pass ir passname(p) begin
        projection = get(ir.options, :linear_projection, nothing)
        group = get(ir.options, :linear_group, nothing)
        for (gi, g) in enumerate(ir.symmetries), c in ir.conditions
            action = g isa LinearAction && projection !== nothing ? projection.actions[group.generators[gi]] : g
            # conditions built on orbit representatives were checked at build time
            # (equivariant dynamics, invariant known data); their rows are not whole orbits
            get(c.info, :orbit_rows, false) === true || _columns_invariant(action, c) ||
                throw(ArgumentError("declared symmetry #$gi is not a symmetry of condition $(c.name): " *
                                    "check equivariance of the dynamics and invariance of the known data"))
            for q in vcat(c.localisers, c.equalities)
                _poly_invariant(action, q) ||
                    throw(ArgumentError("declared symmetry #$gi does not preserve the set of condition $(c.name)"))
            end
        end
        ("$(length(ir.symmetries)) generators verified", (;))
    end
end

# ------------------------------------------------------------------ GF(2)
struct GF2Span
    nbits::Int
    pivots::Vector{Int}                 # pivot bit of each basis vector
    basis::Vector{Vector{UInt64}}       # fully reduced (RREF)
end

@inline _getbit(v::Vector{UInt64}, b::Int) = (v[(b-1)>>6+1] >> ((b - 1) & 63)) & 1 == 1
_lowbit(v::Vector{UInt64}) = (for (k, w) in enumerate(v); w != 0 && return (k - 1) * 64 + trailing_zeros(w) + 1; end; 0)

function _reduce!(S::GF2Span, v::Vector{UInt64})
    for (p, b) in zip(S.pivots, S.basis)
        _getbit(v, p) && (v .⊻= b)
    end
    return v
end

function _addvec!(S::GF2Span, v::Vector{UInt64})
    _reduce!(S, v)
    p = _lowbit(v)
    p == 0 && return false
    for (k, b) in enumerate(S.basis)       # keep RREF
        _getbit(b, p) && (S.basis[k] = b .⊻ v)
    end
    push!(S.pivots, p); push!(S.basis, v)
    return true
end

function _parity(m::PackedMono, pos::Dict{Int,Int}, nwords::Int)
    v = zeros(UInt64, nwords)
    for (x, e) in exponents(m)
        isodd(e) || continue
        b = pos[x]
        v[(b-1)>>6+1] |= UInt64(1) << ((b - 1) & 63)
    end
    return v
end

"Split non-adapted Gram blocks using the exact sign symmetries of the condition and its generators."
Base.@kwdef struct SignBlocks <: AbstractPass
    budget::Float64 = 2e9          # max word operations for the span computation
end

function run_pass!(p::SignBlocks, ir::ProblemIR{T,B}) where {T,B}
    @_timed_pass ir passname(p) begin
        before = Int[]; after = Int[]
        skipped = 0
        for c in ir.conditions
            c.sense == :ge || continue
            isempty(c.blocks) && continue
            any(b -> b.U !== nothing, c.blocks) && continue     # already symmetry-adapted
            append!(before, length(b.basis) for b in c.blocks)
            vars = Set{Int}(condition_vars(c))
            for b in c.blocks
                for m in b.basis
                    union!(vars, indices(m))
                end
            end
            vs = sort!(collect(vars))
            pos = Dict(v => i for (i, v) in enumerate(vs))
            nw = max(1, cld(length(vs), 64))
            gens = Set{Vector{UInt64}}()
            for m in full_support(c)
                push!(gens, _parity(m, pos, nw))
            end
            for q in vcat(c.localisers, c.equalities), (m, _) in q
                push!(gens, _parity(m, pos, nw))
            end
            if length(gens) * length(vs) * nw > p.budget
                skipped += 1
                append!(after, length(b.basis) for b in c.blocks)
                continue
            end
            span = GF2Span(length(vs), Int[], Vector{UInt64}[])
            for v in gens
                any(!iszero, v) && _addvec!(span, copy(v))
            end
            newblocks = GramBlock{B}[]
            for b in c.blocks
                groups = Dict{Vector{UInt64},Vector{PackedMono{B}}}()
                for m in b.basis
                    key = _reduce!(span, _parity(m, pos, nw))
                    push!(get!(() -> PackedMono{B}[], groups, key), m)
                end
                for k in sort!(collect(keys(groups)))
                    push!(newblocks, GramBlock{B}(b.localiser, sort!(groups[k])))
                end
            end
            c.blocks = newblocks
            c.info[:sign_span_rank] = length(span.basis)
            c.info[:sign_group_order_log2] = length(vs) - length(span.basis)
            append!(after, length(b.basis) for b in newblocks)
        end
        ("$(summarize_blocks(before)) → $(summarize_blocks(after))" * (skipped > 0 ? " ($skipped skipped: budget)" : ""),
            (; before, after))
    end
end
