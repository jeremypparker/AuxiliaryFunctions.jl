# period_lorenz (P7) via AuxiliaryFunctions: Parker–Goluskin minimal-period lower bound
#   B·Σ_b quad(g_b, Q_b) − Σ_b quad(Lie(g_b), Q_b) + Lie(V) ≥ 0  (free SOS),  g_b = Lie.(w_b),
# with the repo's w-bases (examples/problems/period_lorenz.jl), V = all monomials of degree
# 1..2d (⊇ the repo's V basis), σ of degree 2d (the repo's db = d), Q_b ⪰ 0, tr ΣQ_b = 1.
# Structure the repo applied by hand is found by the compiler: the forced zeros (the three
# equilibria, exact in Q(√2)) restrict σ's Gram basis to an exact face, and B enters only
# through coupling coefficients (Parameter), so the threshold search re-solves without rebuilding.
# The search maximises the Gram margin t(B) and brackets its zero (regula falsi); every probe
# is checked a posteriori (BigFloat residual, Gram eigenvalues, absorbability).
# Entry point: run_aux(params) -> row.
@isdefined(AUX_COMMON_LOADED) || include(joinpath(@__DIR__, "common_aux.jl"))
include(joinpath(@__DIR__, "..", "problems", "period_lorenz.jl"))

"Build the period model at parameter value B0; returns (m, B, t)."
# default passes without state Scaling: the problem data are already scaled (x/25, t/3), and the
# automatic power-of-two scaling (x → x/2 plus column balancing) made MOSEK stall at d = 3
const PERIOD_PASSES = () -> AbstractPass[CheckSymmetry(), Cancellation(), GramBasis(), SignBlocks(), ForcedZeros(), ParamFaces()]

function period_model(P, params; B0 = 2000.0, fz = get(params, :forced_zeros, true),
        passes = get(params, :scaling, false) ? nothing : PERIOD_PASSES(), cap = get(params, :cap, 1.0))
    m = aux_model(params)
    x = state!(m, aux_dynamics(P))
    declare_symmetries!(m, P)
    fz && forced_zeros!(m, Equilibria())
    passes === nothing || set_passes!(m, passes)
    da, db, dc = P.ansatz.degrees
    # constant w have Lie(w) ≡ 0: their Q rows would only absorb the trace normalisation (Q = e₁e₁ᵀ is a
    # trivial solution for every B), so they are dropped
    # Basis scaling (exact congruence Q → DQD, D a power of two per w): each w is divided by
    # 2^round(log2 max|coef Lie(Lie(w))|) so both B·gᵀQg and (Lg)ᵀQ(Lg) have O(B)·O(1) coefficients
    # (unscaled, the coefficients reach 2e9 at d = 3 and MOSEK stalls near the threshold).
    wscale(w) = get(params, :wscale, true) ?
        2.0^(-round(Int, log2(maximum(abs(Float64(c)) for (_, c) in lie(lie(w, P.dynamics), P.dynamics))))) : 1.0
    gs = [[Lie(to_known([m => rationalize(BigInt, wscale(w)) * c for (m, c) in w])) for w in blk
           if !all(isempty(first(t)) for t in w)] for blk in P.ansatz.w]
    Qs = [@variable(m, [1:length(g), 1:length(g)], PSD, base_name = "Q$k") for (k, g) in enumerate(gs)]
    @variable(m, B in Parameter(B0))
    V = auxfunction!(m, :V, Poly(x; deg = 1:dc))
    e = B * sum(quad(g, Q) for (g, Q) in zip(gs, Qs)) - sum(quad(Lie.(g), Q) for (g, Q) in zip(gs, Qs)) + Lie(V)
    condition!(m, e >= 0; degree = 2db, name = "period")
    @constraint(m, sum(tr(Q) for Q in Qs) == 1)
    t = gram_margin!(m; cap = cap)
    @objective(m, Max, t)
    return m, B, t, Qs
end

function run_aux(params::NamedTuple)
    P = period_lorenz(; problem_kwargs(Base.structdiff(params, NamedTuple{(:lo, :hi, :rtol, :forced_zeros, :cap, :scaling, :maxsolves, :wscale)}))...)
    t0 = time()
    m, B, t, _ = period_model(P, params)
    compile!(m)
    build = time() - t0
    t1 = time()
    r = minimize_parameter!(m, B, t; lo = get(params, :lo, 100.0), hi = get(params, :hi, 4000.0),
        rtol = get(params, :rtol, 1e-4), maxsolves = get(params, :maxsolves, 40))
    solve = time() - t1
    c = r.check
    bound = isnan(r.value) ? NaN : P.period_from_C(r.value)
    chk = c === nothing ? "" : "check: trusted=$(c.trusted) resid=$(round(c.resid_inf; sigdigits = 3)) " *
        "λmin(Gram)=$(round(c.min_eig_gram; sigdigits = 3)) λmin(Q)=$(round(c.min_eig_param; sigdigits = 3)) " *
        "absorb=$(round(c.absorb_ratio; sigdigits = 3))"
    trail = join(["$(round(p.β; sigdigits = 7)):$(p.feasible ? "ok" : "no")($(round(p.t; sigdigits = 3))):$(p.status[1:min(4,end)])" for p in r.trail], " ")
    row = aux_row(P, params, m, bound, build, solve;
        notes = "least certified C=$(round(r.value; sigdigits = 8)) (not certified at $(round(r.lo; sigdigits = 8))); " *
                "$(r.nsolves) solves; " * chk * "; trail=" * trail)
    return merge(row, (status = isnan(r.value) ? "FAILED" : "OPTIMAL", C = r.value, trusted = c === nothing ? false : c.trusted,
        resid = c === nothing ? NaN : c.resid_inf, min_eig_gram = c === nothing ? NaN : c.min_eig_gram,
        min_eig_Q = c === nothing ? NaN : c.min_eig_param))
end
