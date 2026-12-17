# Naive baseline for period_lorenz: the lorenz_general_sdp formulation of
# codex-periods/ODE_Period_Bounds/lorenz_general.jl, solved with MOSEK (the repo uses
# Hypatia in Double64 with tol 1e-24) and wrapped in a bisection on C.
include(joinpath(@__DIR__, "common_naive.jl"))
include(joinpath(@__DIR__, "..", "problems", "period_lorenz.jl"))

# ---- verbatim basis builders from lorenz_general.jl (cross-check of the problem data) ----
function repo_make_bases_even_odd(x, degreex)
    symmetries = [1 1 0]
    basisraw = DynamicPolynomials.monomials(x, 0:degreex)
    b_e = Vector{eltype(basisraw)}(); b_o = Vector{eltype(basisraw)}()
    for ind in eachindex(basisraw)
        powers = exponents(basisraw[ind])
        if all(rem.(symmetries * powers, 2) .== 0)
            b_e = [b_e; basisraw[ind]]
        else
            b_o = [b_o; basisraw[ind]]
        end
    end
    return b_e, b_o
end
function repo_make_polynomial_basis(x, degx)
    basis = repo_make_bases_even_odd(x, degx - 1)[1][2:end]
    for k = 0:degx÷2
        basis = [basis; x[1]^(degx - 2k) * (x[2]^2 + x[3]^2)^k]
    end
    return basis
end
function repo_make_w_bases(x, degx)
    we, wo = repo_make_bases_even_odd(x, degx - 2)
    c1 = 30degx; c2 = 75; g = gcd(c1, c2); c1 ÷= g; c2 ÷= g
    if degx % 2 == 1
        for k = 0:(degx-1)÷2
            we = [we; x[1]^(degx - 1 - 2k) * (x[2]^2 + x[3]^2)^k]
        end
        wo = [wo; c1 * x[1]^(degx - 2) * x[3] - c2 * x[1]^degx]
    else
        for k = 0:(degx-2)÷2
            wo = [wo; x[1]^(degx - 1 - 2k) * (x[2]^2 + x[3]^2)^k]
        end
        we = [we; c1 * x[1]^(degx - 2) * x[3] - c2 * x[1]^degx]
    end
    return we, wo
end
function repo_make_gram_bases(x, degreex)
    monoms1even, monoms1odd = repo_make_bases_even_odd(x, degreex - 2)
    monoms2even, monoms2odd = repo_make_bases_even_odd(x, degreex - 1)
    b_e = [(25^2 * x[1]^2 - 36 * 2) * monoms1even[2:end]; (25^2 * x[2]^2 - 36 * 2) * monoms1even[2:end]; (25 * x[3] - 27) * monoms2even[2:end]]
    b_o = [(25^2 * x[1]^2 - 36 * 2) * monoms1odd; (25^2 * x[2]^2 - 36 * 2) * monoms1odd; (25 * x[3] - 27) * monoms2odd]
    return (b_e, b_o)
end

function check_bases(P, x)
    da, db, dc = P.ansatz.degrees
    same(a, b) = length(a) == length(b) && all(iszero(MP.polynomial(p) - to_dp(q, x)) for (p, q) in zip(a, b))
    we, wo = repo_make_w_bases(x, da); be, bo = repo_make_gram_bases(x, db)
    a = repo_make_polynomial_basis(x, dc)[2:end]
    same(we, P.ansatz.w[1]) && same(wo, P.ansatz.w[2]) && same(be, P.ansatz.s[1]) &&
        same(bo, P.ansatz.s[2]) && same(a, P.ansatz.V)
end

"Build the repo SDP once; returns a closure that re-solves for any C."
function build_period_model(P, params)
    model = Model(MosekTools.Optimizer)
    set_silent(model)
    set_time_limit_sec(model, get(params, :time_limit, 600.0))
    set_attribute(model, "MSK_IPAR_NUM_THREADS", get(params, :threads, 8))
    @polyvar x[1:3]
    ok = check_bases(P, x)
    f = dp_dynamics(P, x)
    L(p) = dot(f, differentiate(p, x))
    gs = [[L(to_dp(w, x)) for w in blk] for blk in P.ansatz.w]
    Lgs = [[L(g) for g in blk] for blk in gs]
    ss = [[to_dp(s, x) for s in blk] for blk in P.ansatz.s]
    a = [to_dp(p, x) for p in P.ansatz.V]
    psd(g) = isempty(g) ? nothing : @variable(model, [1:length(g), 1:length(g)], PSD)
    Qs = [psd(g) for g in gs]; Ps = [psd(s) for s in ss]
    v = @variable(model, [1:length(a)])
    gram(g, Q) = isempty(g) ? 0 : g' * Q * g
    expr1 = sum(gram(gs[i], Qs[i]) for i in eachindex(gs))                     # multiplied by C
    expr2 = -sum(gram(Lgs[i], Qs[i]) for i in eachindex(gs)) + L(dot(v, a)) - sum(gram(ss[i], Ps[i]) for i in eachindex(ss))
    mons = MP.monomials(expr1 + expr2)
    c1 = Dict(m => MP.coefficient(expr1, m) for m in mons)
    c2 = Dict(m => MP.coefficient(expr2, m) for m in mons)
    cons = [@constraint(model, c1[m] + c2[m] == 0) for m in mons]
    @constraint(model, sum(tr(Pm) for Pm in Ps if Pm !== nothing) == sum(length.(ss)))
    function solve_at(C)
        for (k, m) in enumerate(mons)
            e1 = c1[m]; e2 = c2[m]
            e1 isa Number && continue
            for (var, coef) in e1.terms
                set_normalized_coefficient(cons[k], var, Float64(C) * coef + get(e2 isa Number ? Dict() : e2.terms, var, 0.0))
            end
        end
        optimize!(model)
        feas = termination_status(model) == MOI.OPTIMAL && primal_status(model) == MOI.FEASIBLE_POINT
        feas, termination_status(model)
    end
    model, solve_at, ok
end

function run_naive(params::NamedTuple)
    kw = Base.structdiff(params, NamedTuple{(:time_limit, :threads, :lo, :hi, :rtol)})
    P = period_lorenz(; kw...)
    t0 = time()
    model, solve_at, ok = build_period_model(P, params)
    build = time() - t0
    lo = Float64(get(params, :lo, 100.0)); hi = Float64(get(params, :hi, 4000.0)); rtol = get(params, :rtol, 1e-3)
    t1 = time(); nsolve = 0; statuses = String[]
    feas, st = solve_at(hi); nsolve += 1; push!(statuses, "$(round(hi; digits=2)):$st")
    stats = mosek_stats(model)
    if !feas
        solve = time() - t1
        return make_row(; problem = P.name, params, n = 3, degree = P.degree, bound = NaN, status = st,
            build_s = build, solve_s = solve, stats, notes = "C=$hi not certified feasible; bases_match_repo=$ok")
    end
    while hi / lo - 1 > rtol && time() - t1 < get(params, :time_limit, 600.0)
        mid = sqrt(lo * hi)
        feas, st = solve_at(mid); nsolve += 1; push!(statuses, "$(round(mid; digits=2)):$st")
        feas ? (hi = mid) : (lo = mid)
    end
    solve = time() - t1
    # re-solve at the reported C and measure the coefficient-identity residual MOSEK accepted
    solve_at(hi)
    cons = all_constraints(model, AffExpr, MOI.EqualTo{Float64})
    resid = maximum(abs(value(constraint_object(c).func) - constraint_object(c).set.value) for c in cons)
    cmax = maximum(maximum(abs.(values(constraint_object(c).func.terms)); init = 0.0) for c in cons)
    make_row(; problem = P.name, params, n = 3, degree = P.degree, bound = P.period_from_C(hi), status = "OPTIMAL",
        build_s = build, solve_s = solve, stats,
        notes = "least feasible C=$(round(hi; sigdigits=8)) (infeasible/uncertified at $(round(lo; sigdigits=8))); $nsolve MOSEK solves; " *
                "max identity residual $(round(resid; sigdigits=3)) (max coefficient $(round(cmax; sigdigits=3))); bases_match_repo=$ok; trail=" * join(statuses[max(1, end-3):end], " "))
end
