# Exact structural linear algebra: sparse elimination mod p, kernels lifted by
# rational reconstruction and verified exactly, dependent-row detection.

"Sparse row: column *positions* (ascending) and values."
struct SRow
    pos::Vector{Int32}
    val::Vector{ModP}
end

"r - c·s, both sorted."
function _axpy(r::SRow, c::ModP, s::SRow)
    np = Int32[]; nv = ModP[]
    sizehint!(np, length(r.pos) + length(s.pos)); sizehint!(nv, length(r.pos) + length(s.pos))
    i = 1; j = 1
    @inbounds while i <= length(r.pos) || j <= length(s.pos)
        if j > length(s.pos) || (i <= length(r.pos) && r.pos[i] < s.pos[j])
            push!(np, r.pos[i]); push!(nv, r.val[i]); i += 1
        elseif i > length(r.pos) || s.pos[j] < r.pos[i]
            push!(np, s.pos[j]); push!(nv, -(c * s.val[j])); j += 1
        else
            v = r.val[i] - c * s.val[j]
            if !iszero(v)
                push!(np, r.pos[i]); push!(nv, v)
            end
            i += 1; j += 1
        end
    end
    return SRow(np, nv)
end

"""
Incremental sparse echelon form mod p. Rows are reduced on their leading
position; pivot rows are normalised to a leading 1.
"""
mutable struct Echelon
    ncols::Int
    pivots::Dict{Int32,SRow}
end
Echelon(ncols) = Echelon(ncols, Dict{Int32,SRow}())

"Insert a row; return true if it was independent of the rows so far."
function echelon_insert!(E::Echelon, r::SRow)
    while !isempty(r.pos)
        lead = r.pos[1]
        piv = get(E.pivots, lead, nothing)
        if piv === nothing
            c = inv(r.val[1])
            E.pivots[lead] = SRow(r.pos, [v * c for v in r.val])
            return true
        end
        r = _axpy(r, r.val[1], piv)
    end
    return false
end

rank(E::Echelon) = length(E.pivots)

"""
Kernel of the echelon system mod p: one vector per free position, with
value 1 there and 0 on other free positions. Returns (free positions, vectors).
"""
function kernel_modp(E::Echelon; frees = nothing)
    pivpos = sort!(collect(keys(E.pivots)); rev = true)
    free = frees === nothing ? [p for p in 1:E.ncols if !haskey(E.pivots, Int32(p))] : frees
    vecs = Vector{Vector{ModP}}()
    x = zeros(ModP, E.ncols)
    for f in free
        fill!(x, zero(ModP))
        x[f] = one(ModP)
        for p in pivpos
            row = E.pivots[p]
            acc = zero(ModP)
            @inbounds for k in 2:length(row.pos)
                acc += row.val[k] * x[row.pos[k]]
            end
            x[p] = -acc
        end
        push!(vecs, copy(x))
    end
    return free, vecs
end

"Convert an exact sparse matrix's rows to SRows with a column → position map."
function rows_modp(At::SparseMatrixCSC{T}, rows::AbstractVector{Int}, colpos::Vector{Int}) where {T}
    # At = transpose of the matrix: its columns are the rows
    out = SRow[]
    for r in rows
        rng = nzrange(At, r)
        ps = Int32[]; vs = ModP[]
        for k in rng
            c = rowvals(At)[k]
            p = colpos[c]
            p == 0 && continue
            v = ModP(nonzeros(At)[k])
            iszero(v) && continue
            push!(ps, p); push!(vs, v)
        end
        perm = sortperm(ps)
        push!(out, SRow(ps[perm], vs[perm]))
    end
    return out
end

"""
    exact_kernel(L::SparseMatrixCSC{T}) -> Union{Nothing, SparseMatrixCSC{T}}

Affine kernel parametrisation for the system L·[1; z] = 0 (column 1 is the
constant). Returns K with K[1,:] = e_1ᵀ such that {[1; z] : L[1;z] = 0} =
{K·[1; w]}. Columns of L not involved in any row stay free (unit columns).
Computed mod p, lifted by rational reconstruction and verified exactly;
returns `nothing` if lifting/verification fails, and throws
`InfeasibleCancellation` if the system forces 1 = 0.
"""
function exact_kernel(L::SparseMatrixCSC{T,Int}; maxwork::Int = typemax(Int)) where {T}
    m, n = size(L)
    involved = falses(n)
    for j in 1:n
        isempty(nzrange(L, j)) || (involved[j] = true)
    end
    inv_cols = findall(involved)
    # order: involved non-constant columns by decreasing count, constant last
    counts = [length(nzrange(L, j)) for j in inv_cols]
    order = inv_cols[sortperm(counts; rev = true)]
    if involved[1]
        filter!(!=(1), order)
        push!(order, 1)
    end
    colpos = zeros(Int, n)
    for (p, c) in enumerate(order)
        colpos[c] = p
    end
    E = Echelon(length(order))
    Lt = sparse(transpose(L))
    rowsorder = sortperm([length(nzrange(Lt, r)) for r in 1:m])
    for r in rows_modp(Lt, rowsorder, colpos)
        echelon_insert!(E, r)
    end
    if involved[1] && haskey(E.pivots, Int32(length(order)))
        throw(InfeasibleCancellation())
    end
    # Back substitution stores one dense work vector per involved free coordinate.
    w = length(order) - rank(E)
    w > 0 && length(order) > maxwork ÷ w && return nothing
    free, vecs = kernel_modp(E)
    # lift
    Ik = Int[]; Jk = Int[]; Vk = T[]
    # column 1: particular solution (the constant)
    newcol = 1
    push!(Ik, 1); push!(Jk, 1); push!(Vk, one(T))
    constpos = involved[1] ? length(order) : 0
    lifted = Dict{Int,Vector{Tuple{Int,T}}}()
    for (f, v) in zip(free, vecs)
        entries = Tuple{Int,T}[]
        for p in 1:length(order)
            iszero(v[p]) && continue
            q = try
                rational_reconstruct(v[p])
            catch
                return nothing
            end
            push!(entries, (order[p], convert(T, q)))
        end
        lifted[f] = entries
    end
    if constpos != 0
        for (c, val) in lifted[constpos]
            c == 1 && continue
            push!(Ik, c); push!(Jk, 1); push!(Vk, val)
        end
    end
    for f in free
        f == constpos && continue
        newcol += 1
        for (c, val) in lifted[f]
            push!(Ik, c); push!(Jk, newcol); push!(Vk, val)
        end
    end
    for j in 2:n
        involved[j] && continue
        newcol += 1
        push!(Ik, j); push!(Jk, newcol); push!(Vk, one(T))
    end
    K = sparse(Ik, Jk, Vk, n, newcol)
    # exact verification
    R = L * K
    dropzeros!(R)
    nnz(R) == 0 || return nothing
    return K
end

struct InfeasibleCancellation <: Exception end
Base.showerror(io::IO, ::InfeasibleCancellation) =
    print(io, "the conditions are infeasible: exact cancellation forces 1 = 0")

"""
    independent_rows(rows::Vector{SRow}, ncols) -> (keep::Vector{Bool}, inconsistent::Bool)

Peel rows owning a column no other remaining row uses (they are independent),
then eliminate the core mod p. Position `ncols` is the constant column: a row
reducing to a pure constant is inconsistent.
"""
function independent_rows(rows::Vector{SRow}, ncols::Int; constpos::Int = ncols)
    nr = length(rows)
    keep = trues(nr)
    alive = trues(nr)
    cnt = zeros(Int, ncols)
    colrows = [Int[] for _ in 1:ncols]
    for (i, r) in enumerate(rows)
        for p in r.pos
            p == constpos && continue
            cnt[p] += 1
            push!(colrows[p], i)
        end
    end
    queue = [p for p in 1:ncols if cnt[p] == 1]
    while !isempty(queue)
        p = pop!(queue)
        cnt[p] == 1 || continue
        i = 0
        for r in colrows[p]
            if alive[r]
                i = r; break
            end
        end
        i == 0 && continue
        alive[i] = false
        for q in rows[i].pos
            q == constpos && continue
            cnt[q] -= 1
            cnt[q] == 1 && push!(queue, q)
        end
    end
    core = findall(alive)
    inconsistent = false
    if !isempty(core)
        # constant column last; positions are already column indices < constpos
        E = Echelon(ncols)
        lens = [length(rows[i].pos) for i in core]
        for i in core[sortperm(lens)]
            r = rows[i]
            if !echelon_insert!(E, r)
                keep[i] = false
            end
        end
        inconsistent = haskey(E.pivots, Int32(constpos))
    end
    return keep, inconsistent
end
