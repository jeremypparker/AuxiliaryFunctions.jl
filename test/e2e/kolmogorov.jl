# Kolmogorov Galerkin, quadratic V, lower bound on mean dissipation (report 11 values).
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "..", "examples", "auxfn", "kolmogorov.jl"))
@testset "e2e kolmogorov" begin
    r = run_aux(e2e((kx = 1, ky = 4)))
    @test r.status == "OPTIMAL"
    @test r.bound ≈ 0.10345871 atol = 1e-6
    r = run_aux(e2e((kx = 4, ky = 4)))
    @test r.status == "OPTIMAL"
    @test r.bound ≈ 0.06705617 atol = 1e-6
    # non-abelian group (quarter shifts + conjugation): isotypic blocks, rows on orbit representatives
    r = run_aux(e2e((kx = 6, ky = 6)))
    @test r.status == "OPTIMAL"
    @test r.bound ≈ 0.05586230 atol = 1e-6
    @test occursin("non-abelian isotypic", r.notes)
end
