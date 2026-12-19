# Exact cancellation pass.
#
# A support row α of a :ge condition that no Gram product (or localiser
# product) can produce must vanish identically: its coefficient is a *linear*
# constraint on the decisions. Likewise every row of an :eq condition without
# multipliers. These constraints are solved exactly (mod-p elimination,
# rational reconstruction, exact verification) and eliminated by
# reparametrising the decisions, d = H·K·[1; w]. Iterate: the smaller support
# gives a smaller Newton basis, which may expose more unreachable rows.
#
# This finds e.g. V₂ ∈ span{x², y²+z²} for Lorenz and span{E, Z} for
# Kolmogorov (report 11) without being told. It is exact: the constraints are
# implied by the identity "p = Gram form".

"Eliminate exact linear constraints from coefficient rows outside the available Gram span and from multiplier-free identities."
Base.@kwdef struct Cancellation <: AbstractPass
    maxiter::Int = 10
    maxcols::Int = 2_000_000
end

function linear_rows(c::ConditionIR)
    rows = support_rows(c)
    if c.sense == :eq
        return isempty(c.equalities) ? rows : Int[]
    end
    _, _, reach = gram_bases(c)
    return [r for r in rows if !reach(c.monos[r])]
end

function run_pass!(p::Cancellation, ir::ProblemIR{T}) where {T}
    @_timed_pass ir passname(p) begin
        nz0 = nreduced(ir)
        nrows_total = 0
        status = "ok"
        iters = 0
        for it in 1:p.maxiter
            mats = SparseMatrixCSC{T,Int}[]; rowsets = Vector{Int}[]; owners = Int[]
            for (ci, c) in enumerate(ir.conditions)
                rows = linear_rows(c)
                isempty(rows) && continue
                slope = param_matrix(c)
                if slope !== nothing
                    # Only eliminate rows whose equation is independent of the parameter.
                    varying = BitSet(rowvals(slope))
                    filter!(r -> r ∉ varying, rows)
                    isempty(rows) && continue
                end
                push!(mats, c.A); push!(rowsets, rows); push!(owners, ci)
            end
            isempty(mats) && break
            nrows_total += sum(length, rowsets)
            if size(ir.H, 2) > p.maxcols
                status = "skipped (too many columns)"
                break
            end
            K = kernel_of_rows(mats, rowsets)
            if K === nothing
                status = "kernel lift failed; rows kept"
                break
            end
            # exact verification on the products we need anyway
            newA = [dropzeros!(c.A * K) for c in ir.conditions]
            ok = true
            for (q, ci) in enumerate(owners)
                inrows = falses(size(newA[ci], 1)); inrows[rowsets[q]] .= true
                rv = rowvals(newA[ci])
                any(inrows[rv[k]] for k in eachindex(rv)) && (ok = false; break)
            end
            if !ok
                status = "kernel verification failed; rows kept"
                break
            end
            ir.H = dropzeros!(ir.H * K)
            for (c, A) in zip(ir.conditions, newA)
                c.A = A
                slope = param_matrix(c)
                slope === nothing || (c.info[:param_A] = dropzeros!(slope * K))
            end
            mats = nothing; newA = nothing
            iters = it
        end
        _drop_unused_aux!(ir)
        ("$(nz0) → $(nreduced(ir)) decisions, $(nrows_total) linear rows eliminated in $(iters) rounds ($status)",
            (; before = nz0, after = nreduced(ir), rows = nrows_total, status))
    end
end

"""
Reduced decisions that appear in no condition and only in function coefficients
(e.g. the constant of V when only Lie(V) occurs) are fixed to 0: they change
nothing, and a free variable in no constraint can stall interior-point solvers.
"""
function _drop_unused_aux!(ir::ProblemIR{T}) where {T}
    nz1 = size(ir.H, 2)
    used = falses(nz1); used[1] = true
    for c in ir.conditions, A in (c.A, param_matrix(c))
        A === nothing && continue
        for j in 2:nz1
            isempty(nzrange(A, j)) || (used[j] = true)
        end
    end
    H = ir.H
    for j in 2:nz1
        used[j] && continue
        for k in nzrange(H, j)
            ir.dec.kind[rowvals(H)[k]] == :aux || (used[j] = true; break)
        end
    end
    all(used) && return
    keep = findall(used)
    K = sparse(keep, 1:length(keep), ones(T, length(keep)), nz1, length(keep))
    reparametrize!(ir, K)
    return
end
