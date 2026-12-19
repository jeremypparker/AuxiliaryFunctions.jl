# Shared driver: build AuxiliaryFunctions models from the problem data format
# (examples/problems/README.md) and return result rows for the bench harness.
using AuxiliaryFunctions, JuMP, MosekTools, LinearAlgebra
const AF = AuxiliaryFunctions
AUX_COMMON_LOADED = true

include(joinpath(@__DIR__, "..", "problems", "common.jl"))

"Poly (multiset terms) → exact KnownPoly in the model variables."
to_known(p) = polynomial([(c, m) for (m, c) in p])

function aux_dynamics(P)
    d = P.dynamics
    if d.form == :quadratic
        return QuadraticDynamics(d.c, d.L, d.B; n = d.n)
    else
        return PolyDynamics([to_known(fi) for fi in d.f])
    end
end

function aux_set(S)
    isempty(S.ineq) && isempty(S.eq) && return FreeSet()
    return BasicSet([to_known(g) for g in S.ineq]...; eqs = [to_known(h) for h in S.eq])
end

function aux_model(params)
    m = AuxModel(MosekTools.Optimizer)
    set_silent(m)
    set_time_limit_sec(m, Float64(get(params, :time_limit, 600.0)))
    set_attribute(m, "MSK_IPAR_NUM_THREADS", get(params, :threads, 8))
    return m
end

declare_symmetries!(m, P) = foreach(s -> symmetry!(m, SignedPerm(s.perm, s.sign)), P.symmetries)

aux_paramstring(params) = join(["$(k)=$(v)" for (k, v) in pairs(params) if !(k in (:time_limit, :threads))], ",")

aux_solved_ok(model) = termination_status(model) in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL) &&
                       primal_status(model) in (MOI.FEASIBLE_POINT, MOI.NEARLY_FEASIBLE_POINT)

function aux_row(P, params, m, bound, build_s, solve_s; notes = "")
    s = stats(m)
    passlog = join(["$(r.pass): $(r.summary)" for r in compiled(m).ir.log], "; ")
    return (problem = P.name, method = "aux", params = aux_paramstring(params), n = P.n, degree = P.degree,
        bound = Float64(bound), status = string(termination_status(m)), build_s = Float64(build_s),
        solve_s = Float64(solve_s), total_s = Float64(build_s + solve_s), peak_gb = Sys.maxrss() / 2^30,
        n_psd_blocks = s.n_psd_blocks, max_block = s.max_block, n_rows = s.n_rows,
        notes = "decisions $(s.n_decisions)→$(s.n_reduced); scalar blocks $(s.n_scalar_blocks); dropped rows $(s.n_dropped); " *
                "primal=$(primal_status(m)); " * passlog * (isempty(notes) ? "" : "; " * notes))
end

function _solve_and_row(P, params, m, B, t0)
    compile!(m)
    build = time() - t0
    t1 = time()
    optimize!(m)
    solve = time() - t1
    bound = aux_solved_ok(m) ? value(B) : NaN
    extra = (!aux_solved_ok(m) && has_values(m)) ? "unreliable obj=$(objective_value(m))" : ""
    return aux_row(P, params, m, bound, build, solve; notes = extra), m
end

"V ansatz from the problem data: explicit monomial list or all monomials of degree `degs`."
function aux_ansatz(P, vars, degs)
    if haskey(P.ansatz, :V)
        return Span([to_known([m => 1]) for m in P.ansatz.V])
    end
    return Poly(vars; deg = degs)
end

"""
    with_term_sparsity(passes, params) -> passes

Insert `TermSparsity(mode = params.ts, steps = params.ts_steps, unknowns = params.ts_unknowns)`
after `SignBlocks` (or before `Scaling`) when `params` has a `ts` key (`:block` or `:chordal`;
`ts_steps` defaults to `nothing` = stabilisation). Otherwise return `passes` unchanged.
"""
function with_term_sparsity(passes, params)
    haskey(params, :ts) || return passes
    pl = collect(AbstractPass, passes === nothing ? default_passes() : passes)
    tsp = TermSparsity(mode = params.ts, steps = get(params, :ts_steps, nothing),
                       unknowns = get(params, :ts_unknowns, :restrict))
    i = findfirst(x -> x isa SignBlocks, pl)
    i === nothing && (i = something(findfirst(x -> x isa Scaling, pl), length(pl) + 1) - 1)
    insert!(pl, i + 1, tsp)
    return pl
end
const TS_KEYS = (:ts, :ts_steps, :ts_unknowns, :nosym)   # nosym = true: declare no symmetries

"""
Time-average (and :lyapunov) problems: B − Φ − Lie V ≥ 0 on Ω (upper) or
Φ + Lie V − B ≥ 0 (lower).
"""
function aux_time_average(P, params; symmetries = true, passes = nothing)
    t0 = time()
    m = aux_model(params)
    x = state!(m, aux_dynamics(P))
    symmetries && !get(params, :nosym, false) && declare_symmetries!(m, P)
    passes = with_term_sparsity(passes, params)
    passes === nothing || set_passes!(m, passes)
    V = auxfunction!(m, :V, aux_ansatz(P, x, 1:P.degree))
    @variable(m, B)
    Φ = to_known(P.observable)
    S = aux_set(P.sets.Ω)
    if P.direction == :upper
        condition!(m, B - Φ - Lie(V) >= 0; on = S, name = "time_average")
        @objective(m, Min, B)
    else
        condition!(m, Φ + Lie(V) - B >= 0; on = S, name = "time_average")
        @objective(m, Max, B)
    end
    return _solve_and_row(P, params, m, B, t0)
end

"""
Barrier problems (README §4): γ − V(0,x) ≥ 0 on X0, V − Φ ≥ 0 on Ωt,
−∂tV − Lie V ≥ 0 on Ωt; minimise γ.
"""
function aux_barrier(P, params; passes = nothing)
    t0 = time()
    m = aux_model(params)
    x = state!(m, aux_dynamics(P))
    t = time!(m, P.time.T)
    t.index == P.time.index || error("time index mismatch")
    declare_symmetries!(m, P)
    passes === nothing || set_passes!(m, passes)
    V = auxfunction!(m, :V, aux_ansatz(P, [x; t], 0:P.degree))
    @variable(m, γ)
    Φ = to_known(P.observable)
    condition!(m, γ - at(V, t => 0) >= 0; on = aux_set(P.sets.X0), name = "initial")
    condition!(m, V - Φ >= 0; on = aux_set(P.sets.Ωt), name = "unsafe")
    condition!(m, -∂t(V) - Lie(V) >= 0; on = aux_set(P.sets.Ωt), name = "decrease")
    @objective(m, Min, γ)
    return _solve_and_row(P, params, m, γ, t0)
end

"Constructor keywords only (drop harness keys)."
problem_kwargs(params) = (; (k => v for (k, v) in pairs(params) if !(k in (:time_limit, :threads, :nowarm, TS_KEYS...)))...)
