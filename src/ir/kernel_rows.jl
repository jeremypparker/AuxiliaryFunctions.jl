# Lean exact kernel of selected rows of several sparse matrices (used by
# `Cancellation`): the rows are converted straight from the CSC storage of each
# condition's A into a flat mod-p CSR (12 bytes per nonzero), eliminated
# row by row, and the kernel is lifted by rational reconstruction. No copy of
# the selected rows in the exact ring is formed; exact verification is done by
# the caller on A·K (which it needs anyway).

"""
    kernel_of_rows(mats, rowsets) -> Union{Nothing, SparseMatrixCSC{T}}

Affine kernel K (K[1,:] = e₁ᵀ) of the system {A_c[r, :]·[1; z] = 0 : r ∈ rowsets[c]}
over all matrices `mats` (same number of columns). Throws `InfeasibleCancellation`
if the rows force 1 = 0; returns `nothing` if rational reconstruction fails.
"""
function kernel_of_rows(mats::Vector{SparseMatrixCSC{T,Int}}, rowsets::Vector{Vector{Int}}) where {T}
    n = size(mats[1], 2)
    # row slot of every selected row, per matrix
    slot = Vector{Vector{Int32}}()
    nr = 0
    for (A, rows) in zip(mats, rowsets)
        s = zeros(Int32, size(A, 1))
        for r in rows
            nr += 1; s[r] = nr
        end
        push!(slot, s)
    end
    # column counts on the selected rows
    cnt = zeros(Int, n)
    rlen = zeros(Int32, nr)
    for (A, s) in zip(mats, slot)
        rv = rowvals(A)
        for j in 1:n, k in nzrange(A, j)
            q = s[rv[k]]
            q == 0 && continue
            cnt[j] += 1; rlen[q] += 1
        end
    end
    involved = cnt .> 0
    inv_cols = findall(involved)
    order = inv_cols[sortperm(cnt[inv_cols]; rev = true)]
    if involved[1]
        filter!(!=(1), order); push!(order, 1)
    end
    colpos = zeros(Int32, n)
    for (p, c) in enumerate(order)
        colpos[c] = p
    end
    # flat CSR, positions ascending within a row
    ptr = Vector{Int}(undef, nr + 1); ptr[1] = 1
    for q in 1:nr
        ptr[q+1] = ptr[q] + rlen[q]
    end
    pos = Vector{Int32}(undef, ptr[end] - 1); val = Vector{ModP}(undef, ptr[end] - 1)
    fill_ = copy(ptr)
    for (A, s) in zip(mats, slot)
        rv = rowvals(A); nzv = nonzeros(A)
        for j in 1:n, k in nzrange(A, j)
            q = s[rv[k]]
            q == 0 && continue
            f = fill_[q]; pos[f] = colpos[j]; val[f] = ModP(nzv[k]); fill_[q] = f + 1
        end
    end
    slot = nothing; fill_ = nothing
    E = Echelon(length(order))
    for q in sortperm(rlen)
        a, b = ptr[q], ptr[q+1] - 1
        a > b && continue
        ps = pos[a:b]; vs = val[a:b]
        if !issorted(ps)
            p = sortperm(ps); ps = ps[p]; vs = vs[p]
        end
        keep = .!iszero.(vs)
        echelon_insert!(E, SRow(ps[keep], vs[keep]))
    end
    pos = nothing; val = nothing
    if involved[1] && haskey(E.pivots, Int32(length(order)))
        throw(InfeasibleCancellation())
    end
    free, vecs = _kernel_sparse(E)
    Ik = Int[1]; Jk = Int[1]; Vk = T[one(T)]
    constpos = involved[1] ? length(order) : 0
    lifted = Dict{Int,Vector{Tuple{Int,T}}}()
    for (f, v) in zip(free, vecs)
        entries = Tuple{Int,T}[]
        for (p, x) in v
            q = try
                rational_reconstruct(x)
            catch
                return nothing
            end
            push!(entries, (order[p], convert(T, q)))
        end
        lifted[f] = entries
    end
    if constpos != 0
        for (c, x) in lifted[constpos]
            c == 1 && continue
            push!(Ik, c); push!(Jk, 1); push!(Vk, x)
        end
    end
    newcol = 1
    for f in free
        f == constpos && continue
        newcol += 1
        for (c, x) in lifted[f]
            push!(Ik, c); push!(Jk, newcol); push!(Vk, x)
        end
    end
    for j in 2:n
        involved[j] && continue
        newcol += 1
        push!(Ik, j); push!(Jk, newcol); push!(Vk, one(T))
    end
    return sparse(Ik, Jk, Vk, n, newcol)
end

"""
Kernel vectors of an echelon system as sparse (position, value) lists — one per
free position (value 1 there, 0 on the other free positions). Back substitution
over the pivots in decreasing position order, touching only reachable pivots.
"""
function _kernel_sparse(E::Echelon)
    free = [p for p in 1:E.ncols if !haskey(E.pivots, Int32(p))]
    pivpos = sort!(collect(keys(E.pivots)); rev = true)
    # users[q] = pivots whose row contains position q (q > pivot)
    users = Dict{Int32,Vector{Int32}}()
    for (p, row) in E.pivots, k in 2:length(row.pos)
        push!(get!(() -> Int32[], users, row.pos[k]), p)
    end
    vecs = Vector{Vector{Tuple{Int,ModP}}}()
    for f in free
        x = Dict{Int32,ModP}(Int32(f) => one(ModP))
        # pivots affected: transitive users of f, processed in decreasing position
        todo = Set{Int32}()
        stack = Int32[f]
        while !isempty(stack)
            q = pop!(stack)
            for p in get(users, q, Int32[])
                p in todo && continue
                push!(todo, p); push!(stack, p)
            end
        end
        for p in sort!(collect(todo); rev = true)
            row = E.pivots[p]
            acc = zero(ModP)
            for k in 2:length(row.pos)
                acc += row.val[k] * get(x, row.pos[k], zero(ModP))
            end
            iszero(acc) || (x[p] = -acc)
        end
        push!(vecs, [(Int(p), v) for (p, v) in x if !iszero(v)])
    end
    return free, vecs
end
