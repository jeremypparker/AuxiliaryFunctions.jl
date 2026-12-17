# Naive baseline for barrier_time: three Putinar SOS conditions (README §4, :barrier).
include(joinpath(@__DIR__, "common_naive.jl"))
include(joinpath(@__DIR__, "..", "problems", "barrier_time.jl"))

function run_naive(params::NamedTuple)
    kw = Base.structdiff(params, NamedTuple{(:time_limit, :threads)})
    P = barrier_time(; kw...)
    t0 = time()
    model = naive_model(; time_limit = get(params, :time_limit, 600.0), threads = get(params, :threads, 8))
    @polyvar x[1:3]                       # x, y, t
    f = dp_dynamics(P, x)
    ti = P.time.index
    mons = MP.monomials(x, 0:P.degree)   # constant needed: it enters two conditions
    v = @variable(model, [1:length(mons)])
    V = sum(v .* mons)
    LV = sum(differentiate(V, x[i]) * f[i] for i in 1:2)
    dtV = differentiate(V, x[ti])
    V0 = subs(V, x[ti] => 0)
    Φ = to_dp(P.observable, x)
    @variable(model, γ)
    @objective(model, Min, γ)
    X0 = dp_set(P.sets.X0, x); Ωt = dp_set(P.sets.Ωt, x)
    d = P.degree
    sos_on!(model, γ - V0, X0; maxdegree = evenup(d))
    sos_on!(model, V - Φ, Ωt; maxdegree = evenup(d))
    sos_on!(model, -dtV - LV, Ωt; maxdegree = evenup(d + 1))
    build = time() - t0
    t1 = time(); optimize!(model); solve = time() - t1
    bound = solved_ok(model) ? value(γ) : NaN
    notes = "V monomials=$(length(mons)); primal=$(primal_status(model))"
    !solved_ok(model) && has_values(model) && (notes *= "; unreliable obj=$(objective_value(model))")
    make_row(; problem = P.name, params, n = P.n, degree = P.degree, bound, status = termination_status(model),
             build_s = build, solve_s = solve, stats = mosek_stats(model), notes)
end
