# P8 axial periodic orbit: a cheap lower witness for the LE sums (review 28 §B8 (a)).
# The plane q1 = q3 = p1 = p3 = 0 is invariant; on it s = q2 solves s'' = −(6/5)s − s³/5 at E = 3.
# Integrate x and the full 6×6 monodromy over one period (RK4, then a final partial step to the
# exact return s = 0, ṡ > 0); the multiplier moduli give the orbit's exponents log|μ|/T, a lower
# bound for M_k (the maximum over invariant measures) — numerically, not validated.
#   julia --project=bench examples/auxfn/axial_orbit.jl
include(joinpath(@__DIR__, "..", "problems", "lyapunov_hamiltonian.jl"))
using LinearAlgebra, Printf

function axial_orbit_exponents(; E = 3, dt = 1e-4)
    P = lyapunov_hamiltonian(; k = 1, degx = 0, degz = 0, E)
    cf = [[(Float64(c), m) for (m, c) in fi] for fi in P.fibre.f]
    cJ = [[(Float64(c), m) for (m, c) in P.fibre.Df[i][j]] for i in 1:6, j in 1:6]
    ev(t, x) = (s = 0.0; for (c, m) in t; v = c; for i in m; v *= x[i]; end; s += v; end; s)
    rhs(x, Y) = ([ev(cf[i], x) for i in 1:6], [ev(cJ[i, j], x) for i in 1:6, j in 1:6] * Y)
    function step(x, Y, h)
        k1x, k1Y = rhs(x, Y)
        k2x, k2Y = rhs(x .+ h / 2 .* k1x, Y .+ h / 2 .* k1Y)
        k3x, k3Y = rhs(x .+ h / 2 .* k2x, Y .+ h / 2 .* k2Y)
        k4x, k4Y = rhs(x .+ h .* k3x, Y .+ h .* k3Y)
        x .+ h / 6 .* (k1x .+ 2k2x .+ 2k3x .+ k4x), Y .+ h / 6 .* (k1Y .+ 2k2Y .+ 2k3Y .+ k4Y)
    end
    x = [0.0, 0.0, 0.0, 0.0, sqrt(2.0 * E), 0.0]          # s = 0, ṡ = √(2E): H = E
    Y = Matrix{Float64}(I, 6, 6)
    t = 0.0; crossed = 0
    while true
        xn, Yn = step(x, Y, dt)
        if x[2] < 0 && xn[2] >= 0                          # upward crossing of s = 0
            h = dt * (-x[2]) / (xn[2] - x[2])               # refine the final step (two Newton passes)
            for _ in 1:3
                xh, _ = step(x, Y, h)
                h -= xh[2] / xh[5]
            end
            x, Y = step(x, Y, h); t += h
            break
        end
        x, Y = xn, Yn; t += dt
    end
    μ = eigvals(Y)
    le = sort(log.(abs.(μ)) ./ t; rev = true)
    return (T = t, multipliers = μ, exponents = le, drift = maximum(abs, x .- [0, 0, 0, 0, sqrt(2.0 * E), 0]),
            sums = cumsum(le)[1:3])
end

if abspath(PROGRAM_FILE) == @__FILE__
    r = axial_orbit_exponents()
    @printf("period %.10f, return error %.2e\n", r.T, r.drift)
    println("multipliers: ", r.multipliers)
    println("exponents:   ", r.exponents)
    println("top-k sums:  ", r.sums)
end
