# Gram-diagonal scaling (`Scaling(scales = :gram)`).
#
# The diagonal entry Q_ββ of a Gram block multiplies the row x^{2β}. If that row's
# data are of size d_{2β}, the solver sees a Gram matrix whose diagonal spans the
# range of the d's — for Galerkin truncations of dissipative PDEs this is the
# range of ν k⁴ (1e7 for KS at N = 128), which stalls interior-point methods.
#
# Substituting x = S y (S = diag(2^u)) multiplies row α by 2^{u·α}; choose u to
# make 2^{2u·β} d_{2β} ≈ 1 for every basis monomial β, in the least-squares sense
# (with a small ridge towards u = 0), symmetrised over variable orbits of the
# declared symmetries and rounded to integers. `d_α` is the largest |A[α, j]|
# over all reduced columns (decision values are O(1) after column balancing).
# The result is an exactly equivalent problem, like every `Scaling`.

function _row_magnitudes(c::ConditionIR)
    d = zeros(size(c.A, 1))
    for A in (c.A, param_matrix(c))
        A === nothing && continue
        rv = rowvals(A); nzv = nonzeros(A)
        for j in 1:size(A, 2), k in nzrange(A, j)
            d[rv[k]] = max(d[rv[k]], abs(Float64(nzv[k])))
        end
    end
    return d
end

function _gram_scales(ir::ProblemIR{T,B}, p) where {T,B}
    nv = ir.nvars
    rows = Vector{Vector{Tuple{Int,Int}}}()     # exponents of 2β
    rhs = Float64[]
    w = MonoWork()
    for c in ir.conditions
        c.sense == :ge || continue
        isempty(c.blocks) && continue
        d = _row_magnitudes(c)
        rowid = Dict(m => i for (i, m) in enumerate(c.monos))
        cache = is_orbit_rows(c) ? CanonCache{B}(orbit_group(c)) : nothing
        seen = Set{PackedMono{B}}()
        for blk in c.blocks
            blk.localiser == 0 || continue
            for β in blk.basis
                (isconstant(β) || β in seen) && continue
                push!(seen, β)
                sq = monomul(β, β, w)
                key = cache === nothing ? sq : canon!(cache, sq)[1]
                r = get(rowid, key, 0)
                (r == 0 || d[r] == 0) && continue
                push!(rows, [(v, 2e) for (v, e) in exponents(β)])
                push!(rhs, -log2(d[r]))
            end
        end
    end
    u = zeros(Int, nv)
    isempty(rows) && return u
    # normal equations with ridge λ: (MᵀM + λI) u = Mᵀ r
    λ = 1e-3
    N = λ * Matrix{Float64}(I, nv, nv)
    b = zeros(nv)
    for (row, r) in zip(rows, rhs)
        for (i, ei) in row
            b[i] += ei * r
            for (j, ej) in row
                N[i, j] += ei * ej
            end
        end
    end
    uf = Symmetric(N) \ b
    # average over variable orbits of the declared symmetries
    parent = collect(1:nv)
    findr(i) = parent[i] == i ? i : (parent[i] = findr(parent[i]))
    for g in ir.symmetries, i in 1:min(nv, length(g.perm))
        a, bb = findr(i), findr(g.perm[i])
        a == bb || (parent[a] = bb)
    end
    groups = Dict{Int,Vector{Int}}()
    for i in 1:nv
        push!(get!(() -> Int[], groups, findr(i)), i)
    end
    for (_, idx) in groups
        u[idx] .= clamp(round(Int, sum(uf[idx]) / length(idx)), p.minlog2_gram, p.maxlog2)
    end
    return u
end
