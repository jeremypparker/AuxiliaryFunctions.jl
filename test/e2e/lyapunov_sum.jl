# P6 lyapunov_sum: upper bounds on sums of the top k Lyapunov exponents via a
# projective fibre (Compound(x, k) on the sphere), homogenisation (no sphere
# multiplier) and normal forms for the Duffing forcing circle.
#
# Naive (SumOfSquares → MOSEK): Lorenz works only at (2,2) (11.827722; (3,2)…(6,2)
# SLOW_PROGRESS); Duffing (4,2) 0.8878973774 lies *below* the certified lower
# bound 0.8878973801786 of report 14 (so it is not a valid bound).
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "..", "examples", "auxfn", "lyapunov_sum.jl"))

const λ0 = (-11 + sqrt(1201)) / 2           # unstable eigenvalue of the Lorenz origin (sharp for k = 1)
const DUFFING_LO = 0.8878973801786          # certified: sup M₁ > this (report 14)

@testset "e2e lyapunov_sum" begin
    r = run_aux(e2e((system = :lorenz, k = 1, degx = 2, degz = 2)))
    @test r.status == "OPTIMAL"
    @test λ0 - 1e-6 <= r.bound <= λ0 + 1e-4
    r = run_aux(e2e((system = :lorenz, k = 1, degx = 4, degz = 2)))       # naive: SLOW_PROGRESS
    @test r.status == "OPTIMAL"
    @test λ0 - 1e-6 <= r.bound <= λ0 + 1e-4
    # k = 2: the origin gives λ0 − 8/3, a lower bound for the maximal sum
    r = run_aux(e2e((system = :lorenz, k = 2, degx = 2, degz = 2)))
    @test r.status == "OPTIMAL"
    @test r.bound >= λ0 - 8 / 3 - 1e-6
    r = run_aux(e2e((system = :duffing, k = 1, degx = 4, degz = 2, ansatz = :data)))
    @test r.status == "OPTIMAL"
    @test DUFFING_LO - 1e-9 <= r.bound <= 0.8878974
end
