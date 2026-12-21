# P8 lyapunov_hamiltonian (generic 3-dof Hamiltonian on {H = 3}): fibre model with
# homogenisation and normal forms modulo H − E. Naive k = 1 (2,0): 3.0874 (16 s).
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "..", "examples", "auxfn", "lyapunov_hamiltonian.jl"))

@testset "e2e lyapunov_hamiltonian" begin
    r = run_aux(e2e((k = 1, degx = 2, degz = 0)))
    @test r.status == "OPTIMAL"
    @test ref_check(lyapunov_hamiltonian(k = 1), r.bound) == ""
    @test r.bound ≈ 3.0874 atol = 1e-3             # same cone as the naive baseline at degz = 0
    @test occursin("IdealReduce: leading monomials", r.notes) && occursin("Homogenise: lyapunov: z-degree 2", r.notes)
end

@testset "e2e lyapunov_hamiltonian: shifted spectrum (metric) formulation" begin
    # constant metric on the q-projection {V(q) ≤ E}: k = 1 beats every naive rung (naive (2,0) = 3.087;
    # (2,2) and k = 2, 3 run out of memory); k = 2 on the primitive 14-dim sub-bundle of Λ²
    r1 = run_aux(e2e((k = 1, degx = 0, degz = 0, formulation = :shifted, proj = true)))
    @test r1.status == "OPTIMAL"
    @test ref_check(lyapunov_hamiltonian(k = 1), r1.bound) == ""
    @test r1.bound <= 1.39
    @test r1.n_rows < 1000
    r2 = run_aux(e2e((k = 2, degx = 0, degz = 0, formulation = :shifted, proj = true, rtol = 1e-2)))
    @test r2.status == "OPTIMAL"
    @test ref_check(lyapunov_hamiltonian(k = 2), r2.bound) == ""
    @test r2.bound <= 2.14
    @test occursin("sub=primitive m=14", r2.notes)
end
