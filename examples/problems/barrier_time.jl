# P5: finite-horizon time-dependent barrier / extreme-value bound on Van der Pol.
include(joinpath(@__DIR__, "common.jl"))

"""
    barrier_time(; degree = 6, μ = 1, T = 2, center = (0, 1), r0 = 1//4, R2 = 16)

ẋ = y, ẏ = μ(1 − x²)y − x. Variables (x, y, t), t = variable 3 on [0, T].
X0 = {(x−c₁)² + (y−c₂)² ≤ r0²}, Ω = {x² + y² ≤ R2}. Φ = x.

Find V(t,x,y) of total degree ≤ `degree` and γ with
  γ − V(0,·) ≥ 0 on X0,   V − Φ ≥ 0 on [0,T]×Ω,   −∂tV − f·∇V ≥ 0 on [0,T]×Ω;
minimise γ. Then x(t) ≤ γ on [0,T] for every start in X0: V − γ is a time-dependent
barrier separating X0 from the unsafe set {x > γ}.
"""
function barrier_time(; degree = 6, μ = 1, T = 2, center = (0, 1), r0 = 1 // 4, R2 = 16)
    f = [canon([[2] => 1]), canon([[2] => μ, [1, 1, 2] => -μ, [1] => -1])]
    dyn = (form = :terms, n = 2, f = f)
    c1, c2 = center
    X0 = (ineq = [canon([Int[] => r0^2 - c1^2 - c2^2, [1] => 2c1, [2] => 2c2, [1, 1] => -1, [2, 2] => -1])], eq = [])
    Ωx = (ineq = [canon([Int[] => R2, [1, 1] => -1, [2, 2] => -1])], eq = [])
    tbox = canon([[3] => T, [3, 3] => -1])            # t(T − t) ≥ 0
    Ωt = (ineq = [Ωx.ineq[1], tbox], eq = [])
    est = _vdp_reference(dyn, center, r0, T)
    make_problem(; name = "barrier_time", kind = :barrier,
        params = (; degree, μ, T, center, r0, R2),
        n = 2, nvars = 3, varnames = ["x", "y", "t"], dynamics = dyn, observable = pvar(1),
        direction = :upper, sets = (Ω = Ωt, Ωt = Ωt, Ωx = Ωx, X0 = X0), degree,
        time = (index = 3, T = T),
        reference = [(value = est, kind = :estimate, source = "max x(t) over 400 RK4 trajectories from X0 (lower estimate; bound must be ≥)")],
        notes = "Van der Pol μ=$μ. Trajectories from X0 stay well inside Ω (checked in test_problems.jl; max x²+y² ≈ 4.05 < R2=$R2), " *
                "so Ω-restricted conditions are valid. Time is variable 3; the time-average-free 'kind = :barrier' " *
                "conditions are in README §4. No symmetries (X0 breaks x→−x).")
end

function _vdp_reference(dyn, center, r0, T)
    best = -Inf
    for ρ in (0.0, 0.5, 1.0), θ in range(0, 2π; length = 133)[1:end-1]
        x0 = Float64.(collect(center)) .+ ρ * Float64(r0) .* [cos(θ), sin(θ)]
        for x in rk4(dyn, x0, Float64(T), 2e-3)
            best = max(best, x[1])
        end
    end
    round(best; digits = 6)
end
