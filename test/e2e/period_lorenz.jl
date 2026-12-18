# Lorenz minimal-period lower bound (Parker–Goluskin). The naive chain reports OPTIMAL with
# invalid bounds at d = 4, 6 (T ≥ 1.83–1.88 > 1.5586522, the shortest UPO) and weak ones at
# d = 3, 5 (0.5452, 0.615). The repo's validated values are 0.5612 (d=3) and 0.6325 (d=4).
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "..", "examples", "auxfn", "period_lorenz.jl"))
@testset "e2e period_lorenz" begin
    for (d, repo, lo, hi) in ((3, 0.5612, 600.0, 2000.0), (4, 0.6325, 500.0, 2000.0))
        r = run_aux(e2e((degree = d, lo = lo, hi = hi, rtol = 1e-3, tol = 1e-11)))
        @test r.status == "SCREENED_FEASIBLE"   # best checked feasible endpoint, not a solver status
        @test r.screened                        # a-posteriori screen passed (full coverage) at the reported C
        @test r.bound <= 1.5586522              # never crosses the shortest periodic orbit
        @test r.bound >= repo - 2e-3            # at least the repo's validated value
        @test r.min_eig_gram > 0
    end
end
