# Naive baseline for lyapunov_sum.
# :duffing mirrors Parker_Goluskin_LEs/duffing_spherical_projection.jl, solved with MOSEK
#   (the repo's historical MOSEK runs): explicit free multipliers on the circle and the sphere,
#   parity-reduced bases, one SOSCone with Sparsity.SignSymmetry().
# :lorenz has no repo version: generic chain, V from P.ansatz.V, domain = @set(ball ≥ 0, sphere = 0).
include(joinpath(@__DIR__, "common_naive.jl"))
include(joinpath(@__DIR__, "..", "problems", "lyapunov_sum.jl"))

function run_naive(params::NamedTuple)
    kw = Base.structdiff(params, NamedTuple{(:time_limit, :threads)})
    P = lyapunov_sum(; kw...)
    P.params.system == :lorenz && return naive_time_average(P, params)
    t0 = time()
    model = naive_model(; time_limit = get(params, :time_limit, 600.0), threads = get(params, :threads, 8))
    @polyvar X[1:P.nvars]
    F = dp_dynamics(P, X)
    Vb = [dp_monomial(m, X) for m in P.ansatz.V]
    r1b = [dp_monomial(m, X) for m in P.ansatz.multipliers[1].monomials]
    r2b = [dp_monomial(m, X) for m in P.ansatz.multipliers[2].monomials]
    V = dot(Vb, @variable(model, [1:length(Vb)]))
    rho1 = dot(r1b, @variable(model, [1:length(r1b)]))
    rho2 = dot(r2b, @variable(model, [1:length(r2b)]))
    LV = dot(differentiate(V, X), F)
    Φ = to_dp(P.observable, X)
    circle = to_dp(P.ansatz.multipliers[1].constraint, X)     # x3²+x4²−1
    sphere = to_dp(P.ansatz.multipliers[2].constraint, X)     # 1−|z|²
    @variable(model, B)
    residual = B - Φ + LV - rho1 * circle - rho2 * sphere
    @constraint(model, residual in SOSCone(), sparsity = Sparsity.SignSymmetry())
    @objective(model, Min, B)
    build = time() - t0
    t1 = time(); optimize!(model); solve = time() - t1
    bound = solved_ok(model) ? value(B) : NaN
    notes = "repo formulation; V=$(length(Vb)) ρ1=$(length(r1b)) ρ2=$(length(r2b)); primal=$(primal_status(model))"
    !solved_ok(model) && has_values(model) && (notes *= "; unreliable obj=$(objective_value(model))")
    make_row(; problem = P.name, params, n = P.n, degree = P.degree, bound, status = termination_status(model),
             build_s = build, solve_s = solve, stats = mosek_stats(model), notes)
end
