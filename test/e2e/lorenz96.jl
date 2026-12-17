# Lorenz-96 mean energy per site: the uniform equilibrium x = F gives Φ = F²/2 = 32,
# and V = E already proves ⟨Φ⟩ ≤ F²/2, so every degree gives exactly 32.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "..", "examples", "auxfn", "lorenz96.jl"))
@testset "e2e lorenz96" begin
    for n in (8, 32)
        r = run_aux(e2e((n = n, degree = 2)))
        @test r.status == "OPTIMAL"
        @test r.bound ≈ 32 atol = 1e-5
    end
    r = run_aux(e2e((n = 6, degree = 4)))
    @test r.status == "OPTIMAL"
    @test r.bound ≈ 32 atol = 1e-4
    # x₁² observable: no symmetry declared; bound must be ≥ F² = 64 (equilibrium)
    r = run_aux(e2e((n = 8, degree = 2, observable = :x1sq)))
    @test r.status == "OPTIMAL"
    @test r.bound ≥ 64 - 1e-4
end
