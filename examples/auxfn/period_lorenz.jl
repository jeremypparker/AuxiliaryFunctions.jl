# period_lorenz (P7) via AuxiliaryFunctions: Parker–Goluskin minimal-period lower bound
#   B·Σ_b quad(g_b, Q_b) − Σ_b quad(Lie(g_b), Q_b) + Lie(V) ≥ 0  (free SOS of degree 2d),
#   g_b = Lie.(w_b), Q_b ⪰ 0,
# with the repo's w-bases (examples/problems/period_lorenz.jl) and V = all monomials of degree
# 1..2d (⊇ the repo's V basis). The structure the repo applied by hand is found by the compiler:
#   * ForcedZeros: the three equilibria (exact, in Q(√2)) restrict σ's Gram basis to an exact face
#     (the repo hand-wrote s-bases vanishing at them); restores Slater's condition;
#   * B is a JuMP Parameter: it only changes coefficients of the lowered rows, so the threshold
#     search re-solves without rebuilding;
#   * the margin problem (max t, every Gram block ⪰ t·I, Σ tr = Σ dim) replaces feasibility
#     bisection; every probe is checked a posteriori (BigFloat residual, Gram eigenvalues,
#     absorbability) and only screened probes count.
# Exact conditioning transformations (all congruences / changes of units):
#   * time rescaling f → f/2^k (B → B/4^k): coefficients O(1) (`tscale`, log2);
#   * w-basis power-of-two scaling (Q → DQD) from the size of Lie(Lie(w));
#   * Gram-diagonal balancing of the face bases (and Q) from a previous solve (`rebalance` rounds).
# Entry point: run_aux(params) -> row.
@isdefined(AUX_COMMON_LOADED) || include(joinpath(@__DIR__, "common_aux.jl"))
include(joinpath(@__DIR__, "..", "problems", "period_lorenz.jl"))

const PERIOD_KEYS = (:lo, :hi, :rtol, :forced_zeros, :scaling, :maxsolves, :tscale, :rebalance, :verbose, :tol, :precond, :window, :mingain)

# default passes without state Scaling: the data are already scaled (x/25, t/3); the automatic
# x → x/2 plus column balancing made MOSEK stall at d = 3
period_passes(params) = get(params, :scaling, false) ? default_passes() :
    AbstractPass[CheckSymmetry(), Cancellation(), GramBasis(), SignBlocks(), ForcedZeros(), ParamFaces()]

pow2q(k::Int) = k >= 0 ? big(2)^k // 1 : 1 // big(2)^(-k)

"Problem data with the vector field divided by 2^k (time in units of 2^k)."
function time_scaled(P, k::Int)
    k == 0 && return P
    s = 1 // big(2)^k
    f = [[m => s * c for (m, c) in fi] for fi in P.dynamics.f]
    return merge(P, (dynamics = merge(P.dynamics, (f = f,)),))
end

"""
Build the period model (time-scaled data `Ps`). `Rq[b]` is an exact rational transform of
the w-basis of block b (w′ = Rq·w, i.e. Q = Rqᵀ Q′ Rq), `gscales` the Gram face-basis
scales/transforms (`set_gram_scales!`). Returns (m, B, t, Qs).
"""
function period_model(Ps, params; B0 = 1.0, Rq = nothing, gscales = nothing,
        fz = get(params, :forced_zeros, true))
    m = aux_model(params)
    if haskey(params, :tol)                        # tighter MOSEK tolerances (the check decides validity)
        for a in ("MSK_DPAR_INTPNT_CO_TOL_PFEAS", "MSK_DPAR_INTPNT_CO_TOL_DFEAS", "MSK_DPAR_INTPNT_CO_TOL_REL_GAP")
            set_attribute(m, a, params.tol)
        end
    end
    x = state!(m, aux_dynamics(Ps))
    declare_symmetries!(m, Ps)
    fz && forced_zeros!(m, Equilibria())
    set_passes!(m, period_passes(params))
    gscales === nothing || set_gram_scales!(m, gscales)
    da, db, dc = Ps.ansatz.degrees
    # constant w have Lie(w) ≡ 0 (their Q rows would only absorb the normalisation): dropped.
    # Each w is divided by 2^round(log2 max|coef Lie(Lie(w))|) (exact congruence of Q).
    ws = [[w for w in blk if !all(isempty(first(t)) for t in w)] for blk in Ps.ansatz.w]
    k0(w) = -round(Int, log2(maximum(abs(Float64(c)) for (_, c) in lie(lie(w, Ps.dynamics), Ps.dynamics))))
    wk = [[to_known([mm => pow2q(k0(w)) * c for (mm, c) in w]) for w in blk] for blk in ws]
    if Rq !== nothing
        wk = [[sum(Rq[b][i, j] * wk[b][j] for j in eachindex(wk[b]) if !iszero(Rq[b][i, j])) for i in eachindex(wk[b])]
              for b in eachindex(wk)]
    end
    gs = [[Lie(w) for w in blk] for blk in wk]
    Qs = [@variable(m, [1:length(g), 1:length(g)], PSD, base_name = "Q$k") for (k, g) in enumerate(gs)]
    @variable(m, B in Parameter(B0))
    V = auxfunction!(m, :V, Poly(x; deg = 1:dc))
    e = B * sum(quad(g, Q) for (g, Q) in zip(gs, Qs)) - sum(quad(Lie.(g), Q) for (g, Q) in zip(gs, Qs)) + Lie(V)
    condition!(m, e >= 0; degree = 2db, name = "period")
    t = gram_margin!(m; normalize = true)          # Σ tr X_b = Σ dim X_b: t is a relative margin ≤ 1
    @objective(m, Max, t)
    return m, B, t, Qs
end

"Exact rational w-basis transforms from a solved model: Q = UᵀU ⇒ w′ = U·w (cumulative)."
function q_transforms(Qs, Rq; bits = 24, reg = 1e-12)
    out = Matrix{Rational{BigInt}}[]
    for (b, Qv) in enumerate(Qs)
        Q = Matrix(value.(Qv)); k = size(Q, 1)
        F = cholesky(Symmetric(Q + reg * max(tr(Q), 1e-300) / k * I); check = false)
        R = Matrix{Rational{BigInt}}(I, k, k)
        if issuccess(F)
            U = Matrix(F.U)
            for i in 1:k
                sc = maximum(abs, U[i, :])
                for j in i:k
                    R[i, j] = AuxiliaryFunctions._dyadic(U[i, j], sc, bits)
                end
            end
        end
        push!(out, Rq === nothing ? R : R * Rq[b])
    end
    return out
end

function run_aux(params::NamedTuple)
    P = period_lorenz(; problem_kwargs(Base.structdiff(params, NamedTuple{PERIOD_KEYS}))...)
    k = get(params, :tscale, 6)                   # f/64: Lorenz coefficients 30, 84, 75 → O(1)
    Ps = time_scaled(P, k)
    s2 = 4.0^k                                     # C = B·4^k
    lo = get(params, :lo, 100.0); hi = get(params, :hi, 4000.0)
    rtol = get(params, :rtol, 1e-4)
    # Continuation (design pass 6): a coarse margin search, then rounds that precondition the model
    # exactly at the current least certified B (Gram-diagonal balancing of the face bases and of Q)
    # and search a window [B(1−δ), B] below it; stop when a round gains < `mingain`.
    rounds = get(params, :rebalance, 12)
    δ = get(params, :window, 0.08)
    mingain = get(params, :mingain, 2e-3)
    t0 = time()
    build = 0.0; solve = 0.0; nsolves = 0
    Rq = nothing; gsc = nothing
    best = nothing
    phases = String[]
    local m, r
    for round_ in 0:rounds
        tb = time()
        m, B, t, Qs = period_model(Ps, params; B0 = hi / s2, Rq, gscales = gsc)
        compile!(m)
        build += time() - tb
        ts = time()
        r = minimize_parameter!(m, B, t; lo = lo / s2, hi = hi / s2, rtol = round_ == 0 ? max(rtol, 1e-2) : rtol,
            maxsolves = get(params, :maxsolves, 40), verbose = get(params, :verbose, false))
        solve += time() - ts
        nsolves += r.nsolves
        push!(phases, "r$round_: $(round(r.value * s2; sigdigits = 7))")
        gain = (best === nothing || isnan(r.value)) ? 0.0 : 1 - r.value / best.r.value
        improved = !isnan(r.value) && (best === nothing || r.value < best.r.value)
        improved && (best = (r = r, m = m))
        best === nothing && break
        round_ > 0 && gain < mingain && break
        round_ == rounds && break
        # precondition at the least certified B of this round (exact congruences)
        set_parameter_value(B, best.r.value); optimize!(m)
        if get(params, :precond, :diag) == :chol
            gsc = gram_transforms_from(m); Rq = q_transforms(Qs, Rq)
        else
            gsc = gram_scales_from(m)
            qk = [Matrix{Rational{BigInt}}(Diagonal([pow2q(round(Int, log2(sqrt(max(value(Q[i, i]), 1e-30)))))
                   for i in axes(Q, 1)])) for Q in Qs]
            Rq = Rq === nothing ? qk : [qk[b] * Rq[b] for b in eachindex(qk)]
        end
        hi = best.r.value * s2 * (1 + 1e-4); lo = hi * (1 - δ)
    end
    best === nothing && (best = (r = r, m = m))
    r = best.r; m = best.m
    c = r.check
    C = r.value * s2
    # report only the best *checked feasible* endpoint: a finite C from the search is not by
    # itself a solved problem (unknown probes and failed screens never prove infeasibility)
    ok = !isnan(C) && r.feasible && c !== nothing && c.screened
    bound = ok ? P.period_from_C(C) : NaN
    chk = c === nothing ? "" : "check: screened=$(c.screened) coverage=$(c.coverage.checked)/$(c.coverage.total) resid=$(round(c.resid_inf; sigdigits = 3)) " *
        "λmin(Gram)=$(round(c.min_eig_gram; sigdigits = 3)) λmin(Q)=$(round(c.min_eig_param; sigdigits = 3)) " *
        "absorb=$(round(c.absorb_ratio; sigdigits = 3))"
    trail = join(["$(round(p.β * s2; sigdigits = 7)):$(p.outcome == :feasible ? "ok" : p.outcome == :unknown ? "unknown" : "no")($(round(p.t; sigdigits = 3))):$(p.status[1:min(4,end)])" for p in r.trail], " ")
    row = aux_row(P, params, m, bound, build, solve;
        notes = "least screened-feasible C=$(round(C; sigdigits = 8)) (no screened certificate found at $(round(r.lo * s2; sigdigits = 8))); " *
                "$nsolves solves; time f/2^$k; continuation " * join(phases, " ") * "; " * chk * "; trail=" * trail)
    return merge(row, (status = ok ? "SCREENED_FEASIBLE" : "NO_SCREENED_POINT", C = ok ? C : NaN, screened = ok,
        resid = c === nothing ? NaN : c.resid_inf, min_eig_gram = c === nothing ? NaN : c.min_eig_gram,
        min_eig_Q = c === nothing ? NaN : c.min_eig_param))
end
