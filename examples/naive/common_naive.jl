# The "old chain": DynamicPolynomials → SumOfSquares (SOSCone, @set domains with Putinar
# multipliers) → MOSEK. No symmetry reduction or other tricks beyond what the user's
# own paper code does. Shared by examples/naive/<problem>.jl.
using JuMP, SumOfSquares, DynamicPolynomials, MosekTools, LinearAlgebra
import MultivariatePolynomials as MP
@isdefined(Mosek) || (const Mosek = MosekTools.Mosek)
NAIVE_COMMON_LOADED = true

include(joinpath(@__DIR__, "..", "problems", "common.jl"))

"Poly (multiset terms) → DynamicPolynomials polynomial in variables x."
function to_dp(p, x)
    isempty(p) && return zero(x[1]) + 0.0
    terms = [Float64(c) * prod(x[i] for i in m; init = one(x[1])) for (m, c) in p]
    MP.polynomial(terms)
end
to_dp_exact(p, x) = isempty(p) ? zero(x[1]) * 0 // 1 : sum(Rational{BigInt}(c) * prod(x[i] for i in m; init = one(x[1])) for (m, c) in p)
dp_monomial(m, x) = prod(x[i] for i in m; init = one(x[1]))

function dp_dynamics(P, x)
    d = to_terms(P.dynamics)
    [to_dp(fi, x) for fi in d.f]
end

function dp_set(S, x)
    eqs = [to_dp(h, x) for h in S.eq]
    ineqs = [to_dp(g, x) for g in S.ineq]
    isempty(eqs) && isempty(ineqs) && return nothing
    alg = isempty(eqs) ? FullSpace() : algebraic_set(eqs)
    isempty(ineqs) ? alg : basic_semialgebraic_set(alg, ineqs)
end

function naive_model(; time_limit = 600.0, threads = 8)
    model = SOSModel(MosekTools.Optimizer)
    set_silent(model)
    set_time_limit_sec(model, time_limit)
    set_attribute(model, "MSK_IPAR_NUM_THREADS", threads)
    model
end

evenup(d) = iseven(d) ? d : d + 1

"Add `p ≥ 0 on S` as in the papers: SOSCone with a @set domain (Putinar), else global SOS."
function sos_on!(model, p, S; maxdegree = evenup(MP.maxdegree(p)), sparsity = nothing)
    sp = sparsity === nothing ? Sparsity.NoPattern() : sparsity
    if S === nothing
        @constraint(model, p in SOSCone(), sparsity = sp)
    else
        @constraint(model, p in SOSCone(), domain = S, maxdegree = maxdegree, sparsity = sp)
    end
end

"PSD block count, largest block, rows, from the MOSEK task actually solved."
function mosek_stats(model)
    stats = (n_psd_blocks = -1, max_block = -1, n_rows = -1, n_scalar = -1)
    try
        task = unsafe_backend(model).task
        nb = Mosek.getnumbarvar(task)
        dims = [Mosek.getdimbarvarj(task, j) for j in 1:nb]
        ncone = try Mosek.getnumcone(task) catch; 0 end
        nafe = try Mosek.getnumafe(task) catch; 0 end
        stats = (n_psd_blocks = nb, max_block = isempty(dims) ? 0 : maximum(dims),
                 n_rows = Mosek.getnumcon(task), n_scalar = Mosek.getnumvar(task))
    catch err
        @warn "mosek_stats failed" err
    end
    stats
end

paramstring(params) = join(["$(k)=$(v)" for (k, v) in pairs(params) if !(k in (:time_limit, :threads))], ",")

function make_row(; problem, params, n, degree, bound, status, build_s, solve_s, stats, notes = "", method = "naive")
    (problem = problem, method = method, params = paramstring(params), n = n, degree = degree,
     bound = Float64(bound), status = string(status), build_s = Float64(build_s), solve_s = Float64(solve_s),
     total_s = Float64(build_s + solve_s), peak_gb = Sys.maxrss() / 2^30,
     n_psd_blocks = stats.n_psd_blocks, max_block = stats.max_block, n_rows = stats.n_rows, notes = notes)
end

solved_ok(model) = termination_status(model) in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL) &&
                   primal_status(model) in (MOI.FEASIBLE_POINT, MOI.NEARLY_FEASIBLE_POINT)

"""
Generic time-average (and :lyapunov) naive run: V = Σ v_α x^α over all monomials of degree
1..P.degree (or `P.ansatz.V`), residual `B − Φ − f·∇V` (upper) / `Φ + f·∇V − B` (lower) ≥ 0 on P.sets.Ω.
"""
function naive_time_average(P, params; sparsity = nothing, sign_flip_V = false)
    t0 = time()
    time_limit = get(params, :time_limit, 600.0); threads = get(params, :threads, 8)
    model = naive_model(; time_limit, threads)
    @polyvar x[1:P.nvars]
    f = dp_dynamics(P, x)
    mons = haskey(P.ansatz, :V) ? [dp_monomial(m, x) for m in P.ansatz.V] :
           MP.monomials(x, 1:P.degree)
    v = @variable(model, [1:length(mons)])
    V = sum(v[i] * mons[i] for i in eachindex(mons))
    LV = sum(MP.differentiate(V, x[i]) * f[i] for i in 1:P.dynamics.n)
    Φ = to_dp(P.observable, x)
    @variable(model, B)
    S = dp_set(P.sets.Ω, x)
    if P.direction == :upper
        res = B - Φ - LV
        @objective(model, Min, B)
    else
        res = Φ + LV - B
        @objective(model, Max, B)
    end
    con = sos_on!(model, res, S; sparsity)
    build = time() - t0
    t1 = time()
    optimize!(model)
    solve = time() - t1
    st = termination_status(model)
    bound = solved_ok(model) ? value(B) : NaN
    notes = "V monomials=$(length(mons)); primal=$(primal_status(model)); dual=$(dual_status(model))"
    if !solved_ok(model) && has_values(model)
        notes *= "; unreliable obj=$(objective_value(model))"
    end
    make_row(; problem = P.name, params, n = P.n, degree = P.degree, bound, status = st,
             build_s = build, solve_s = solve, stats = mosek_stats(model), notes)
end

