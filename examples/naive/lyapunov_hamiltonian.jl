# Naive baseline for lyapunov_hamiltonian (P8): mirrors
# Parker_Goluskin_LEs/hamiltonian_spherical_projection.jl `optimise_bound(k, degx, degz)`:
#   B − Φ + LV ≥ ρ₁(H − E) + ρ₂(R² − |x|²) + ρ₃(1 − |z|²)   (SOSCone, Sparsity.SignSymmetry())
#   ρ₂ ≥ 0                                                    (SOSCone, Sparsity.SignSymmetry())
# with V, ρ₁, ρ₂, ρ₃ free polynomials on the bases in P.ansatz, min B.
# The repo builds invariant bases with SymbolicWedderburn for its B3 × tangent group; this generic system
# keeps only z → −z, whose invariants are exactly the even-z monomials listed in P.ansatz (no Wedderburn
# needed). The repo's (unused) `Symmetry.Pattern` is omitted, as there.
include(joinpath(@__DIR__, "common_naive.jl"))
include(joinpath(@__DIR__, "..", "problems", "lyapunov_hamiltonian.jl"))

function run_naive(params::NamedTuple)
    kw = Base.structdiff(params, NamedTuple{(:time_limit, :threads)})
    P = lyapunov_hamiltonian(; kw...)
    t0 = time()
    model = naive_model(; time_limit = get(params, :time_limit, 600.0), threads = get(params, :threads, 8))
    @polyvar X[1:P.nvars]
    F = dp_dynamics(P, X)
    freepoly(mons) = isempty(mons) ? zero(X[1]) * 0.0 :
        dot([dp_monomial(m, X) for m in mons], @variable(model, [1:length(mons)]))
    V = freepoly(P.ansatz.V)
    mult = Dict(mu.name => (freepoly(mu.monomials), to_dp(mu.constraint, X), length(mu.monomials)) for mu in P.ansatz.multipliers)
    ρ1, energy, n1 = mult["rho1 energy"]
    ρ2, ball, n2 = mult["rho2 ball"]
    ρ3, sphere, n3 = mult["rho3 sphere"]
    LV = dot(differentiate(V, X), F)
    Φ = to_dp(P.observable, X)
    @variable(model, B)
    residual = B - Φ + LV - ρ1 * energy - ρ2 * ball - ρ3 * sphere
    @constraint(model, residual in SOSCone(), sparsity = Sparsity.SignSymmetry())
    @constraint(model, ρ2 in SOSCone(), sparsity = Sparsity.SignSymmetry())
    @objective(model, Min, B)
    build = time() - t0
    println("BUILD_DONE build_s=$(round(build; digits = 1)) maxrss_gb=$(round(Sys.maxrss() / 2^30; digits = 2))"); flush(stdout)
    t1 = time()
    MOI.Utilities.attach_optimizer(model)      # SumOfSquares bridges + copy into MOSEK, timed separately for the logs
    println("ATTACHED copy_s=$(round(time() - t1; digits = 1)) maxrss_gb=$(round(Sys.maxrss() / 2^30; digits = 2))"); flush(stdout)
    optimize!(model); solve = time() - t1
    bound = solved_ok(model) ? value(B) : NaN
    notes = "repo formulation (generic H); V=$(length(P.ansatz.V)) ρ1=$n1 ρ2=$n2 ρ3=$n3; build=$(round(build; digits = 1))s; " *
            "primal=$(primal_status(model))"
    !solved_ok(model) && has_values(model) && (notes *= "; unreliable obj=$(objective_value(model))")
    make_row(; problem = P.name, params, n = P.n, degree = P.degree, bound, status = termination_status(model),
             build_s = build, solve_s = solve, stats = mosek_stats(model), notes)
end
