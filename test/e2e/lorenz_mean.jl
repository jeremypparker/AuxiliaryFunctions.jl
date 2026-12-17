# Lorenz time averages: ⟨z⟩ ≤ ρ − 1 = 27 is sharp (equilibria), at every degree.
# The naive chain returns SLOW_PROGRESS for degree ≥ 4 (bench/results/lorenz_mean.csv).
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "..", "examples", "auxfn", "lorenz_mean.jl"))
@testset "e2e lorenz_mean" begin
    for d in (2, 4, 6, 8)
        r = run_aux(e2e((degree = d, observable = :z)))
        @test r.status == "OPTIMAL"
        @test r.bound ≈ 27 atol = 1e-5
    end
    r = run_aux(e2e((degree = 2, observable = :x2)))
    @test r.bound ≈ 8 // 3 * 27 atol = 1e-4
    r = run_aux(e2e((degree = 8, observable = :z2)))
    @test r.status == "OPTIMAL"
    @test r.bound ≥ 729 - 1e-3            # equilibria give z² = 729: no valid bound is lower
    @test r.bound ≈ 729 rtol = 1e-6
end
