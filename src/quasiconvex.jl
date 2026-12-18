# Quasiconvex parameter search (design pass 6).
#
# A Parameter β that multiplies a Gram form of a PSD decision (β·aᵀQa, Q ⪰ 0)
# makes feasibility monotone in β (recorded as `monotone` on the coupling).
# Instead of bisecting on solver feasibility flags, solve the *margin* problem
# max t (every Gram block ⪰ t·I, `gram_margin!`) at each β: t(β) is a
# nondecreasing function whose zero is the threshold β*. Regula falsi
# (Illinois) on t(β) brackets β* in a few solves; only the parameter changes
# between solves (row coefficients), the model is never rebuilt. A probe counts
# as feasible only if t > 0 *and* the a-posteriori check passes (the solver status
# is not trusted either way: MOSEK reports OPTIMAL for invalid period certificates).

"""
    minimize_parameter!(m, β, t; lo, hi, rtol = 1e-4, maxsolves = 40, check = true, verbose = false)

Smallest β (to relative accuracy `rtol`) at which the margin problem
`max t` has t > 0 and (if `check`) the `check_certificate` screen passes. The
objective must already be `Max t`. Returns `(value, feasible, lo, t, check, nsolves, trail)`:
`value` is the best *checked feasible* endpoint (`feasible = true`), `value = NaN` if no
feasible β ≤ 2^8·hi was found. Each trail probe has an `outcome`: `:feasible`
(t > 0 and screened), `:margin_nonpositive` (t ≤ 0) or `:unknown` (no solution, or
t > 0 that failed the screen); neither of the last two proves infeasibility, they only
move the lower end of the search bracket.
"""
function minimize_parameter!(m, β::JuMP.VariableRef, t::JuMP.VariableRef; lo::Real, hi::Real, rtol::Real = 1e-4,
        maxsolves::Int = 40, check::Bool = true, verbose::Bool = false, cap::Real = Inf)
    cs = [c for c in get(aux(m).options, :bilinear, BilinearCoupling[]) if c.param == β]
    isempty(cs) && @warn "minimize_parameter!: $β multiplies no decision expression"
    all(c -> c.monotone, cs) || @warn "minimize_parameter!: monotonicity in $β not proved syntactically; results assume it"
    trail = NamedTuple[]
    function probe(b)
        JuMP.set_parameter_value(β, b)
        JuMP.optimize!(m)
        st = JuMP.termination_status(m)
        tv = JuMP.has_values(m) ? JuMP.value(t) : NaN
        okst = st in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL)
        chk = (check && JuMP.has_values(m)) ? check_certificate(m) : nothing
        # with the a-posteriori check, the check decides (a stalled solve whose iterate passes it is a
        # valid certificate); without it, require an OPTIMAL/ALMOST_OPTIMAL status
        feas = tv > 0 && (chk === nothing ? okst : chk.screened)
        outcome = feas ? :feasible : (isfinite(tv) && tv <= 0) ? :margin_nonpositive : :unknown
        r = (β = Float64(b), t = Float64(tv), status = string(st), feasible = feas, outcome = outcome,
            screened = chk === nothing ? missing : chk.screened, chk = chk)
        push!(trail, r)
        verbose && @info "probe" r.β r.t r.status r.outcome
        return r
    end
    if !isfinite(cap)             # read a cap `t ≤ c` from the model, if any
        for c in JuMP.all_constraints(m, JuMP.VariableRef, MOI.LessThan{Float64})
            JuMP.constraint_object(c).func == t && (cap = JuMP.constraint_object(c).set.upper)
        end
        for c in JuMP.all_constraints(m, JuMP.AffExpr, MOI.LessThan{Float64})
            f = JuMP.constraint_object(c).func
            (length(f.terms) == 1 && haskey(f.terms, t)) && (cap = JuMP.constraint_object(c).set.upper / f.terms[t])
        end
    end
    lo = Float64(lo); hi = Float64(hi)
    rh = probe(hi)
    k = 0
    while !rh.feasible && k < 8
        lo = hi; hi *= 2; k += 1
        rh = probe(hi)
    end
    rh.feasible || return (value = NaN, feasible = false, lo = lo, t = NaN, check = rh.chk, nsolves = length(trail), trail = trail)
    rl = probe(lo)
    while rl.feasible && length(trail) < maxsolves
        hi = lo; rh = rl
        lo /= 2
        rl = probe(lo)
    end
    side = 0
    width = hi / lo
    while hi / lo - 1 > rtol && length(trail) < maxsolves
        tl, th = rl.t, rh.t
        geo = sqrt(lo * hi)
        b = geo
        # safeguard: a secant step is used only while it keeps halving the bracket (t(β) is noisy
        # near the threshold: the margin there is at the solver's accuracy)
        shrinking = log(hi / lo) <= 0.5 * log(width)
        width = hi / lo
        if shrinking && isfinite(tl) && isfinite(th) && tl < 0 < th && th < cap * (1 - 1e-6)
            wl = side == -1 ? 0.5 : 1.0     # Illinois: halve the weight of a retained endpoint
            wh = side == 1 ? 0.5 : 1.0
            b = (lo * wh * th - hi * wl * tl) / (wh * th - wl * tl)
            # keep away from the endpoints; finish just above a converged root
            δ = (hi - lo) * 0.02
            b = clamp(b, lo + δ, hi - δ)
            hi / lo - 1 < 10rtol && (b = min(hi - δ, b * (1 + rtol / 4)))
        end
        r = probe(b)
        if r.feasible
            hi = b; rh = r; side = 1
        else
            lo = b; rl = r; side = -1
        end
    end
    return (value = hi, feasible = rh.feasible, lo = lo, t = rh.t, check = rh.chk, nsolves = length(trail), trail = trail)
end
