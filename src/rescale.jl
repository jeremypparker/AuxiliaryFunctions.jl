# Rescale-and-retry from a preliminary solve.
#
# When the interior-point solver stalls (SLOW_PROGRESS, NUMERICAL_ERROR, …) the
# stalled iterate is usually close to optimal and tells us the size of every
# Gram diagonal entry Q_ββ. Substituting x = S y with S = diag(2^u) multiplies
# Q_ββ by 2^{2u·β}; we choose integer u by least squares so the diagonal becomes
# ≈ 1 (symmetrised over variable orbits), apply that exact scaling to the IR,
# re-lower into the same JuMP model and solve again. Analytic Gram estimates
# (`Scaling(scales = :gram)`) are close but systematically off for Galerkin PDE
# truncations; the stalled iterate is not.
#
# Controlled by `aux(m).options[:rescale_retries]` (default 2; 0 disables).

const _RETRY_STATUSES = (MOI.SLOW_PROGRESS, MOI.NUMERICAL_ERROR, MOI.ITERATION_LIMIT, MOI.OTHER_ERROR,
    MOI.ALMOST_OPTIMAL, MOI.ALMOST_INFEASIBLE, MOI.ALMOST_DUAL_INFEASIBLE, MOI.UNKNOWN_RESULT_STATUS)

"Gram diagonal Q_mm (in the current scaled coordinates) of condition i, as Dict(monomial => value)."
function gram_diagonal(cp::CompiledProblem, i::Int)
    c = cp.ir.conditions[i]
    lc = cp.conditions[i]
    B = typeof(c).parameters[2]
    out = Dict{PackedMono{B},Float64}()
    for (blk, Q) in zip(c.blocks, lc.grams)
        blk.localiser == 0 || continue
        if blk.F !== nothing
            # face block (ForcedZeros): Gram matrix Fᵀ X F over the monomial basis
            X = Q isa JuMP.VariableRef ? fill(JuMP.value(Q), 1, 1) : Matrix{Float64}(JuMP.value.(Q))
            Ff = Matrix{Float64}(blk.F)
            G = Ff' * X * Ff
            for (a, m) in enumerate(blk.basis)
                out[m] = get(out, m, 0.0) + G[a, a]
            end
        elseif blk.U === nothing
            if Q isa JuMP.VariableRef
                out[blk.basis[1]] = get(out, blk.basis[1], 0.0) + JuMP.value(Q)
            else
                for (a, m) in enumerate(blk.basis)
                    out[m] = get(out, m, 0.0) + JuMP.value(Q[a, a])
                end
            end
        else
            H = Q isa JuMP.VariableRef ? fill(complex(JuMP.value(Q)), 1, 1) : ComplexF64.(JuMP.value.(Q))
            k = size(H, 1)
            f = blk.hermitian ? 2.0 : 1.0
            U = Matrix(blk.U)
            for (a, m) in enumerate(blk.basis), comp in 1:blk.ncomp
                u = U[a, (comp-1)*k+1:comp*k]
                out[m] = get(out, m, 0.0) + f * real(dot(u, H * u))
            end
        end
    end
    return out
end

"Least-squares integer log2 scales: 2u·β ≈ target[β], ridge λ, averaged over variable orbits."
function _ls_log2_scales(nv::Int, eqs, symmetries; λ = 1e-2, lo = -12, hi = 12)
    N = λ * Matrix{Float64}(I, nv, nv)
    b = zeros(nv)
    for (ex, r) in eqs
        for (i, ei) in ex
            b[i] += 2ei * r
            for (j, ej) in ex
                N[i, j] += 4ei * ej
            end
        end
    end
    uf = Symmetric(N) \ b
    parent = collect(1:nv)
    findr(i) = parent[i] == i ? i : (parent[i] = findr(parent[i]))
    for g in symmetries, i in 1:min(nv, length(g.perm))
        a, c = findr(i), findr(g.perm[i])
        a == c || (parent[a] = c)
    end
    u = zeros(Int, nv)
    groups = Dict{Int,Vector{Int}}()
    for i in 1:nv
        push!(get!(() -> Int[], groups, findr(i)), i)
    end
    for (_, idx) in groups
        u[idx] .= clamp(round(Int, sum(uf[idx]) / length(idx)), lo, hi)
    end
    return u
end

"Scales from the current (stalled) Gram values: make every diagonal entry ≈ 1."
function retry_scales(cp::CompiledProblem)
    ir = cp.ir
    eqs = Tuple{Vector{Tuple{Int,Int}},Float64}[]
    for i in eachindex(ir.conditions)
        ir.conditions[i].sense == :ge || continue
        for (m, q) in gram_diagonal(cp, i)
            (isconstant(m) || !(q > 1e-12)) && continue
            push!(eqs, (exponents(m), -log2(q)))
        end
    end
    return _ls_log2_scales(ir.nvars, eqs, ir.symmetries)
end

"Exact extra scaling x = 2^u y of an already scaled IR (rows, localisers, column balance)."
function rescale!(ir::ProblemIR{T}, u::Vector{Int}) where {T}
    for c in ir.conditions
        d = [_pow2(T, sum(e * u[i] for (i, e) in exponents(m); init = 0)) for m in c.monos]
        c.A = sparse(Diagonal(d)) * c.A
        slope = param_matrix(c)
        slope === nothing || (c.info[:param_A] = sparse(Diagonal(d)) * slope)
        c.localisers = [_scale_poly(g, u) for g in c.localisers]
        c.equalities = [_scale_poly(h, u) for h in c.equalities]
        # forced-zero face bases (ForcedZeros): F·m(x) with x = 2^u y is F·D·m(y), D = diag(2^{u·β})
        for b in c.blocks
            b.F === nothing && continue
            b.F = b.F * sparse(Diagonal([_pow2(T, sum(e * u[i] for (i, e) in exponents(m); init = 0)) for m in b.basis]))
        end
        c.info[:scaled] = true
    end
    s = get(ir.options, :scales, zeros(Int, ir.nvars))
    ir.options[:scales] = s .+ u
    _balance_columns!(ir)
    return ir
end

"Delete everything `lower!` added to the JuMP model."
function unlower!(m::JuMP.Model, cp::CompiledProblem)
    # solvers rarely support deleting PSD variables: drop the solver copy, edit the cache
    be = JuMP.backend(m)
    be isa MOI.Utilities.CachingOptimizer && be.state != MOI.Utilities.NO_OPTIMIZER &&
        MOI.Utilities.reset_optimizer(be)
    for lc in cp.conditions
        lc.constraint === nothing || JuMP.delete(m, lc.constraint)
    end
    for cr in get(cp.ir.options, :link_constraints, Any[])
        JuMP.is_valid(m, cr) && JuMP.delete(m, cr)
    end
    # per-lowering state of `post_lower!` (Gram-margin normalisation); the parameter-row
    # refresh data (`:elimination`) is rebuilt by the next `lower!`
    for cr in get(cp.ir.options, :post_lower_constraints, Any[])
        JuMP.is_valid(m, cr) && JuMP.delete(m, cr)
    end
    cp.ir.options[:post_lower_constraints] = Any[]
    haskey(m.ext, :aux) && delete!(aux(m).options, :elimination)
    user = Set(v for v in cp.ir.dec.jumpvar if v !== nothing)
    owned = Set{JuMP.VariableRef}()
    for lc in cp.conditions, Q in lc.grams
        Q isa JuMP.VariableRef ? push!(owned, Q) : foreach(x -> x isa JuMP.VariableRef ? push!(owned, x) : union!(owned, keys(x.terms)), Q)
    end
    for S in (MOI.PositiveSemidefiniteConeTriangle, MOI.HermitianPositiveSemidefiniteConeTriangle)
        for cr in JuMP.all_constraints(m, Vector{JuMP.VariableRef}, S)
            vs = JuMP.constraint_object(cr).func
            !isempty(vs) && first(vs) in owned && JuMP.delete(m, cr)
        end
    end
    for lc in cp.conditions, Q in lc.grams
        vs = Q isa JuMP.VariableRef ? [Q] : unique!(JuMP.VariableRef[v for x in Q
            for v in (x isa JuMP.VariableRef ? (x,) : keys(x.terms))])
        isempty(vs) || JuMP.delete(m, vs)
    end
    for zj in cp.z
        zj isa JuMP.VariableRef && !(zj in user) && JuMP.is_valid(m, zj) && JuMP.delete(m, zj)
    end
    for v in get(cp.ir.options, :multiplier_vars, JuMP.VariableRef[])
        JuMP.is_valid(m, v) && JuMP.delete(m, v)
    end
    return nothing
end

"""
    relower!(m, u; reason = "") -> CompiledProblem

Rescale the compiled IR exactly by x = 2^u y and re-lower it into the same JuMP
model (`unlower!`, `rescale!`, `lower!`, `post_lower!`). Parameter-row refresh
data, the Gram-margin normalisation and forced-zero face bases follow the new
scaling, as does the shifted-spectrum β link. User PSD faces (`ParamFaces`)
live on user variables and are kept.
"""
function relower!(m::JuMP.Model, u::Vector{Int}; reason::AbstractString = "", pass::AbstractString = "RescaleRetry")
    p = aux(m)
    cp = p.compiled
    cp === nothing && throw(ArgumentError("model not compiled"))
    unlower!(m, cp)
    GC.gc()                     # release the stalled solver copy before re-lowering
    any(!iszero, u) && rescale!(cp.ir, u)      # u = 0: re-lower only (no column re-balancing)
    t0 = time_ns()
    z, Hf, lowered, tl = lower!(m, cp.ir)
    post_lower!(m, cp.ir, lowered)
    p.compiled = CompiledProblem(cp.ir, z, Hf, lowered, cp.build_seconds, cp.lower_seconds + tl, cp.coefftype)
    link = get(m.ext, :shifted_parameter_link, nothing)
    link === nothing || _lower_shift_parameter!(m, p.compiled, link.u, link.p, link.beta)
    log!(cp.ir, pass, (time_ns() - t0) / 1e9,
        (isempty(reason) ? "" : "after $(reason): ") * "extra log2 scales in [$(minimum(u)), $(maximum(u))]";
        scales = u, status = reason)
    return p.compiled
end

"""
Default number of rescale retries: 2, but 0 for parameter (bilinear) and Gram-margin
problems, whose drivers search on the margin and the a-posteriori check rather than
on the solver status (a stalled margin probe is an answer, not a failure). Set
`aux(m).options[:rescale_retries]` to override.
"""
_default_rescale_retries(p::AuxProblem) =
    (margin_variable(p) !== nothing || !isempty(get(p.options, :bilinear, ()))) ? 0 : 2
