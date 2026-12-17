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
            blocks = SparseMatrixCSC{T,Int}[]
            for c in ir.conditions
                rows = linear_rows(c)
                isempty(rows) && continue
                push!(blocks, c.A[rows, :])
            end
            isempty(blocks) && break
            L = reduce(vcat, blocks)
            nrows_total += size(L, 1)
            if size(L, 2) > p.maxcols
                status = "skipped (too many columns)"
                break
            end
            K = exact_kernel(L)
            if K === nothing
                status = "kernel lift failed; rows kept"
                break
            end
            reparametrize!(ir, K)
            iters = it
        end
        ("$(nz0) → $(nreduced(ir)) decisions, $(nrows_total) linear rows eliminated in $(iters) rounds ($status)",
            (; before = nz0, after = nreduced(ir), rows = nrows_total, status))
    end
end
