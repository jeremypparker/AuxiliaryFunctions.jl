# A-posteriori validity check of a solved aux model (not a proof).
#
# MOSEK accepts coefficient residuals that are large relative to the Gram
# margins; on the Lorenz period problem the naive chain reports OPTIMAL with
# bounds that cross the true value. This check recomputes, for the solution
# actually returned:
#
#   * the decisions d = H·[1; z] in BigFloat, with every bilinear coupling
#     U = β·Q re-imposed *exactly* (β the rational parameter value; Q projected
#     onto the PSD cone if it has negative eigenvalues);
#   * the coefficient residual e = D_s·C·d − Σ_blocks (Gram form) of every
#     :ge condition, in BigFloat (scaled coordinates, an exactly equivalent
#     problem);
#   * the minimum eigenvalue λ_b of every Gram block (X = Y + t·I with a margin);
#   * the minimum-norm correction (ΔX, ΔV) with L·ΔX + C_V·ΔV = e (all Gram
#     blocks jointly; the function-valued decisions V are free) and the part of
#     e that cannot be absorbed.
#
# screened ⇔ every condition is covered by the check (full coverage), e is
# absorbable by ONE joint correction (the function-valued decisions V are shared by
# all conditions; unabsorbed part ≤ 1e-6‖e‖∞ + 1e-13·max|coefficient|) and
# ‖ΔX_b‖_F < λ_b for every block: then X_b + ΔX_b ⪰ 0 is a Gram decomposition up
# to the Float64 accuracy of the correction solve. This is a numerical screen, not
# a proof (Float64 eigenvalues and pseudo-inverse, a tolerated remainder): the flag
# is called `screened`, not `trusted`/`verified`.
#
# Coverage: :ge conditions without equality multipliers, symmetry-adapted blocks
# or orbit-representative rows, and :eq conditions without multipliers or blocks.
# Any other condition is listed in `coverage.skipped` and makes `screened` false.

function _bf_values(cp::CompiledProblem)
    ir = cp.ir
    z = BigFloat[1; [BigFloat(JuMP.value(v)) for v in cp.z]]
    H = ir.H
    d = zeros(BigFloat, size(H, 1))
    rv = rowvals(H); nzv = nonzeros(H)
    for j in 1:size(H, 2), k in nzrange(H, j)
        d[rv[k]] += BigFloat(nzv[k]) * z[j]
    end
    return d
end

_bfmat(X::JuMP.VariableRef) = fill(BigFloat(JuMP.value(X)), 1, 1)
_bfmat(X) = BigFloat.(JuMP.value.(X))

"""
    check_certificate(m; prec = 256) -> NamedTuple

Screen the current solution numerically. Recompute covered coefficient residuals
with `prec` bits of precision and estimate one correction for the Gram blocks
and shared auxiliary-function coefficients.

The `screened` flag requires full `coverage` and a correction within the Gram
margins. The correction and eigenvalue computations use floating-point arithmetic.
`coverage` contains `checked`, `total` and `skipped`. Orbit-representative rows,
linear symmetry projections, symmetry-adapted blocks and equality multipliers fall outside coverage.
The result also contains `resid_inf`, `resid_rel`, `unabsorbed`, `min_eig_gram`,
`min_eig_param`, `absorb_ratio`, `blocks` and `notes`.
"""
function check_certificate(m; prec::Int = 256)
    cp = compiled(m)
    cp === nothing && throw(ArgumentError("model not compiled"))
    ntot = length(cp.ir.conditions)
    JuMP.has_values(m) || return (screened = false, coverage = (checked = 0, total = ntot, skipped = String["no solution"]),
        resid_inf = NaN, resid_rel = NaN, unabsorbed = NaN,
        min_eig_gram = NaN, min_eig_param = NaN, absorb_ratio = NaN, blocks = Tuple{Float64,Float64}[], notes = "no solution")
    ir = cp.ir
    p = aux(m)
    notes = String[]
    setprecision(BigFloat, prec) do
        d = _bf_values(cp)
        decidx = Dict{JuMP.VariableRef,Int}()
        for (i, v) in enumerate(ir.dec.jumpvar)
            v === nothing || (decidx[v] = i)
        end
        dval(v) = haskey(decidx, v) ? d[decidx[v]] : BigFloat(JuMP.value(v))
        affval(a) = BigFloat(a.constant) + sum((BigFloat(c) * dval(v) for (v, c) in a.terms); init = zero(BigFloat))
        # ---- bilinear couplings re-imposed exactly
        min_eig_param = Inf
        for c in get(p.options, :bilinear, BilinearCoupling[])
            β = BigFloat(exact(JuMP.parameter_value(c.param)))
            Q = [affval(c.Q[i, j]) for i in axes(c.Q, 1), j in axes(c.Q, 2)]
            Qf = Symmetric(Float64.(Q))
            λ, V = eigen(Qf)
            min_eig_param = min(min_eig_param, minimum(λ; init = Inf))
            if minimum(λ; init = 0.0) < 0
                Q = BigFloat.(V * Diagonal(max.(λ, 0.0)) * V')
                push!(notes, "Q projected to PSD (λmin $(round(minimum(λ); sigdigits = 3)))")
                for i in axes(Q, 1), j in axes(Q, 2)
                    a = c.Q[i, j]
                    if length(a.terms) == 1 && iszero(a.constant) && isone(first(values(a.terms)))
                        v = first(keys(a.terms))
                        haskey(decidx, v) && (d[decidx[v]] = Q[i, j])
                    end
                end
            end
            for i in axes(Q, 1), j in i:size(Q, 2)
                u = c.U[i, j]
                haskey(decidx, u) && (d[decidx[u]] = β / BigFloat(c.scale) * Q[i, j])
            end
        end
        tm = margin_variable(p)
        tval = tm === nothing ? zero(BigFloat) : BigFloat(JuMP.value(tm))
        u = get(ir.options, :scales, nothing)
        resid_inf = 0.0; scale = 0.0
        # joint correction system over all covered conditions: rows (condition, monomial),
        # Gram columns per block, V columns shared by every condition
        Lr = Int[]; Lc = Int[]; Lv = Float64[]
        Vr = Int[]; Vj = Int[]; Vv = Float64[]
        evec = Float64[]
        nrow = 0; col0 = 0
        blkcols = UnitRange{Int}[]; blkdims = Int[]; lams = Float64[]
        skipped = String[]; checked = 0
        for (ci, c) in enumerate(ir.conditions)
            reason = c.sense == :eq ? (isempty(c.equalities) && isempty(c.blocks) ? nothing : "equality condition with multipliers") :
                     haskey(c.info, :linear_rows) ? "linear symmetry projection and adapted Gram blocks" :
                     !isempty(c.equalities) ? "equality multipliers" :
                     any(b -> b.U !== nothing, c.blocks) ? "symmetry-adapted blocks" :
                     get(c.info, :orbit_rows, false) ? "orbit-representative rows" : nothing
            if reason !== nothing
                push!(skipped, "$(c.name): $reason")
                continue
            end
            checked += 1
            res = Dict{eltype(c.monos),BigFloat}()
            sc = get(c.info, :scaled, false) && u !== nothing
            C = c.C
            slope = get(c.info, :param_C, nothing)
            slope === nothing || (C = dropzeros!(C + c.info[:param_theta][] * slope))
            rv = rowvals(C); nzv = nonzeros(C)
            for j in 1:size(C, 2)
                iszero(d[j]) && continue
                for k in nzrange(C, j)
                    mm = c.monos[rv[k]]
                    s = sc ? BigFloat(2)^sum(e * u[i] for (i, e) in exponents(mm); init = 0) : one(BigFloat)
                    res[mm] = get(res, mm, zero(BigFloat)) + s * BigFloat(nzv[k]) * d[j]
                end
            end
            scale = max(scale, maximum(x -> Float64(abs(x)), values(res); init = 0.0))
            rowid = Dict{eltype(c.monos),Int}()
            rid(mm) = get!(rowid, mm, length(rowid) + 1)
            for (bi, blk) in enumerate(c.blocks)
                X = _bfmat(cp.conditions[ci].grams[bi])
                X = X + tval * I
                push!(lams, isempty(X) ? Inf : eigmin(Symmetric(Float64.(X))))
                g = blk.localiser == 0 ? nothing : convert_poly(SPoly{BigFloat,_B(eltype(c.monos))}, c.localisers[blk.localiser])
                if blk.F === nothing
                    bas = [SPoly{BigFloat,_B(eltype(c.monos))}(mm, one(BigFloat)) for mm in blk.basis]
                else
                    Ft = sparse(transpose(blk.F))
                    bas = [begin
                        q = SPoly{BigFloat,_B(eltype(c.monos))}()
                        for kk in nzrange(Ft, p_)
                            addto!(q.terms, blk.basis[rowvals(Ft)[kk]], BigFloat(nonzeros(Ft)[kk]))
                        end
                        q
                    end for p_ in 1:size(blk.F, 1)]
                end
                k = length(bas)
                gb = g === nothing ? bas : [b * g for b in bas]
                col = col0
                for a in 1:k, b in a:k
                    col += 1
                    mult = a == b ? 1 : 2
                    prod = gb[a] * bas[b]
                    for (mm, cc) in prod.terms
                        res[mm] = get(res, mm, zero(BigFloat)) - mult * X[a, b] * cc
                        push!(Lr, nrow + rid(mm)); push!(Lc, col); push!(Lv, mult * Float64(cc))
                    end
                end
                push!(blkcols, col0+1:col); push!(blkdims, k)
                col0 = col
            end
            # function-valued decisions (V) are free and shared: columns keyed by the decision index
            for j in 1:size(C, 2)
                ir.dec.kind[j] == :aux || continue
                for k in nzrange(C, j)
                    mm = c.monos[rv[k]]
                    s = sc ? 2.0^sum(e * u[i] for (i, e) in exponents(mm); init = 0) : 1.0
                    push!(Vr, nrow + rid(mm)); push!(Vj, j); push!(Vv, s * Float64(nzv[k]))
                end
            end
            for mm in keys(res)
                rid(mm)
            end
            e = zeros(length(rowid))
            for (mm, v) in res
                e[rowid[mm]] = Float64(v)
            end
            resid_inf = max(resid_inf, maximum(abs, e; init = 0.0))
            append!(evec, e)
            nrow += length(rowid)
        end
        jcols = sort!(unique(Vj))
        jpos = Dict(j => col0 + i for (i, j) in enumerate(jcols))
        L = sparse(vcat(Lr, Vr), vcat(Lc, [jpos[j] for j in Vj]), vcat(Lv, Vv), nrow, col0 + length(jcols))
        unabsorbed, dX = _joint_correction(L, evec)
        blocks = Tuple{Float64,Float64}[]
        for (bi, rng) in enumerate(blkcols)
            k = blkdims[bi]
            fro2 = 0.0
            col = 0
            for a in 1:k, b in a:k
                col += 1
                fro2 += (a == b ? 1 : 2) * dX[rng[col]]^2
            end
            push!(blocks, (lams[bi], sqrt(fro2)))
        end
        min_eig_gram = minimum(first, blocks; init = Inf)
        absorb_ratio = maximum(b -> b[2] / max(b[1], 0.0), blocks; init = 0.0)
        ok_abs = unabsorbed <= 1e-6 * resid_inf + 1e-13 * max(scale, 1.0)
        full = isempty(skipped) && checked > 0
        screened = full && ok_abs && all(b -> b[1] > b[2], blocks)
        ok_abs || push!(notes, "residual not absorbable by one joint correction (unabsorbed $(round(unabsorbed; sigdigits = 3)))")
        isempty(skipped) || push!(notes, "not covered: " * join(skipped, ", "))
        return (screened = screened, coverage = (checked = checked, total = length(ir.conditions), skipped = skipped),
            resid_inf = resid_inf, resid_rel = resid_inf / max(scale, 1e-300),
            unabsorbed = unabsorbed, min_eig_gram = min_eig_gram, min_eig_param = min_eig_param,
            absorb_ratio = absorb_ratio, blocks = blocks, notes = join(notes, "; "))
    end
end

"""
Minimum-norm correction Δ with L·Δ = e (SVD pseudo-inverse plus one refinement step):
returns (max |L·Δ − e|, Δ). One system for all conditions, so shared columns (V)
get a single value.
"""
function _joint_correction(L::AbstractMatrix, e::AbstractVector)
    size(L, 1) == 0 && return (0.0, zeros(size(L, 2)))
    Lp = pinv(Matrix(L))
    dX = Lp * e
    dX .+= Lp * (e - L * dX)
    return maximum(abs, L * dX - e; init = 0.0), dX
end
