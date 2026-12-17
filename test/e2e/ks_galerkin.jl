# Kuramoto–Sivashinsky odd Galerkin truncation, quadratic V (background method).
# N = 32 stalled (SLOW_PROGRESS) before Gram-diagonal rescaling from the stalled iterate.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "..", "examples", "auxfn", "ks_galerkin.jl"))
@testset "e2e ks_galerkin" begin
    for N in (16, 32)
        r = run_aux(e2e((N = N, degree = 2)))
        @test r.status == "OPTIMAL"
        @test r.bound ≈ 110.29176 atol = 1e-3
    end
end
