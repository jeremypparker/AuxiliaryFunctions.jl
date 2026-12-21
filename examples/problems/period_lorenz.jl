# P7: lower bound on the minimal period of Lorenz UPOs, Parker & Goluskin arXiv:2510.13650.
# Mirrors C:/Users/jparker002/projects/codex-periods/ODE_Period_Bounds/lorenz_general.jl
# (bases reproduced with DynamicPolynomials' increasing graded-lex order; the naive
# script cross-checks them against the verbatim DynamicPolynomials code).
include(joinpath(@__DIR__, "common.jl"))

# graded lex, increasing, variables x1 > x2 > x3 (DynamicPolynomials/MP ≥ 0.5 order)
function _dp_monomials(nv, degs)
    out = Vector{Int}[]
    for d in degs
        ms = monomial_list(collect(1:nv), d:d)
        expo(m) = [count(==(i), m) for i in 1:nv]
        sort!(ms; by = expo)                     # lex increasing on exponent vectors
        append!(out, ms)
    end
    out
end
_mono(m) = [m => 1]
function _even_odd(degreex)
    b = _dp_monomials(3, 0:degreex)
    ev = filter(m -> iseven(count(i -> i in (1, 2), m)), b)
    od = filter(m -> isodd(count(i -> i in (1, 2), m)), b)
    ev, od
end
_x1pow_r2(p, k) = pmul(canon([fill(1, p) => 1]), reduce(pmul, fill(canon([[2, 2] => 1, [3, 3] => 1]), k); init = constpoly(1)))

function _w_bases(degx)
    we, wo = _even_odd(degx - 2)
    we = [_mono(m) for m in we]; wo = [_mono(m) for m in wo]
    c1, c2 = 30degx, 75
    g = gcd(c1, c2); c1 ÷= g; c2 ÷= g
    special = canon([vcat(fill(1, degx - 2), [3]) => c1, fill(1, degx) => -c2])
    if isodd(degx)
        for k in 0:(degx-1)÷2
            push!(we, _x1pow_r2(degx - 1 - 2k, k))
        end
        push!(wo, special)
    else
        for k in 0:(degx-2)÷2
            push!(wo, _x1pow_r2(degx - 1 - 2k, k))
        end
        push!(we, special)
    end
    we, wo
end

function _gram_bases(degreex)
    m1e, m1o = _even_odd(degreex - 2)
    m2e, m2o = _even_odd(degreex - 1)
    q1 = canon([[1, 1] => 625, Int[] => -72]); q2 = canon([[2, 2] => 625, Int[] => -72]); q3 = canon([[3] => 25, Int[] => -27])
    mul(q, ms) = [pmul(q, _mono(m)) for m in ms]
    be = vcat(mul(q1, m1e[2:end]), mul(q2, m1e[2:end]), mul(q3, m2e[2:end]))
    bo = vcat(mul(q1, m1o), mul(q2, m1o), mul(q3, m2o))
    be, bo
end

function _V_basis(degx)
    iseven(degx) || error("V degree must be even")
    basis = [_mono(m) for m in _even_odd(degx - 1)[1][2:end]]
    for k in 0:degx÷2
        push!(basis, _x1pow_r2(degx - 2k, k))
    end
    basis[2:end]
end

"""
    period_lorenz(; degree = 3)

`degree` = d selects the repo's ladder (da, db, dc) = (d, d, 2d). The scaled Lorenz system
ẋ = [30y − 30x, 84x − 75xz − 3y, 75xy − 8z] is Lorenz(σ=10, ρ=28, β=8/3) with X = 25x and
τ = t/3. For fixed C the condition (README §4, :period) is a feasibility SDP; the least
feasible C gives T_min ≥ 6π/√C in the original time.
"""
function period_lorenz(; degree = 3, da = degree, db = degree, dc = 2degree)
    f = [canon([[2] => 30, [1] => -30]),
         canon([[1] => 84, [1, 3] => -75, [2] => -3]),
         canon([[1, 2] => 75, [3] => -8])]
    dyn = (form = :terms, n = 3, f = f)
    we, wo = _w_bases(da)
    be, bo = _gram_bases(db)
    a = _V_basis(dc)
    repo = Dict((3, 3, 6) => 1128 // 1, (4, 4, 8) => 888 // 1, (5, 5, 10) => 488 // 1, (6, 6, 12) => 325 // 1,
                (7, 7, 14) => 15559 // 10, (8, 8, 16) => 14626 // 100)
    pf(C) = 6π / sqrt(Float64(C))
    ref = Any[(value = 1.5586522107161747, kind = :attained,
               source = "Period of the Lorenz AB orbit, Viswanath, Physica D 190 (2004), p. 121")]
    if haskey(repo, (da, db, dc))
        C = repo[(da, db, dc)]
        push!(ref, (value = pf(C), kind = :bound, C = C,
            source = "ODE_Period_Bounds README: tryvalidate(lorenz_general_sdp($C, $da, $db, $dc)) (validated; numerical optimum is slightly lower C)" *
                     ((da == 7) ? " — README value 15559/10 is weaker than d=6; probably meant 155.59" : "")))
    end
    make_problem(; name = "period_lorenz", kind = :period, params = (; degree, da, db, dc), n = 3,
        varnames = ["x", "y", "z"], dynamics = dyn, observable = nothing, direction = :lower,
        sets = (Ω = (ineq = [], eq = []),), degree = dc,
        ansatz = (w = [we, wo], s = [be, bo], V = a, degrees = (da, db, dc)),
        symmetries = [(name = "(x,y,z)→(−x,−y,z)", perm = [1, 2, 3], sign = [-1, -1, 1])],
        reference = ref, period_from_C = pf,
        notes = "Scaled coordinates (×1/25, time ×1/3). Bases are split into symmetry-even/odd blocks as in the repo; " *
                "s-bases vanish at the nonzero equilibria (625x²=72, 25z=27): forced zeros. Bound = least feasible C by bisection.")
end
