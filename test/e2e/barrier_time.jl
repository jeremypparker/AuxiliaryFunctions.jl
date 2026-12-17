# Time-dependent barrier on Van der Pol: max x(t) over t ∈ [0,2] from X0.
# Simulation gives 1.698217 (a lower estimate); naive SumOfSquares gives 1.69823 at degree 6.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "..", "examples", "auxfn", "barrier_time.jl"))
@testset "e2e barrier_time" begin
    r4 = run_aux(e2e((degree = 4,)))
    @test r4.status == "OPTIMAL"
    @test r4.bound ≈ 1.72652 atol = 1e-3          # naive degree 4: 1.7265217
    r6 = run_aux(e2e((degree = 6,)))
    @test r6.status == "OPTIMAL"
    @test 1.698217 - 1e-6 ≤ r6.bound ≤ 1.6983    # valid (≥ simulation) and tight
end
