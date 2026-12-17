# Unit tests: SymmetryBlocks (abelian signed-permutation character blocks, rows on
# orbit representatives). Every bound must agree with the unadapted pipeline.
using Test, AuxiliaryFunctions, JuMP
import MosekTools
const AF = AuxiliaryFunctions

quiet() = optimizer_with_attributes(MosekTools.Mosek.Optimizer, "QUIET" => true)   # Clarabel stalls on bridged Hermitian blocks
static_dyn(n) = PolyDynamics(n) do x
    [0 * x[i] for i in 1:n]
end
shift(n) = SignedPerm([mod1(i + 1, n) for i in 1:n], ones(Int, n))
reflect(n) = SignedPerm([mod1(2 - i, n) for i in 1:n], ones(Int, n))
const NOSYM = [CheckSymmetry(), Cancellation(), GramBasis(), SignBlocks(), Scaling()]

"min γ s.t. γ − p ≥ 0 (on S); returns (γ, stats, IR pass log)."
function solve_min(n, pfun; on = nothing, degree = nothing, gens = [shift(n)], passes = nothing)
    m = AuxModel(quiet())
    x = state!(m, static_dyn(n))
    for g in gens
        symmetry!(m, g)
    end
    passes === nothing || set_passes!(m, passes)
    @variable(m, γ)
    S = on === nothing ? nothing : on(x)
    kw = (; (S === nothing ? () : (on = S,))..., (degree === nothing ? () : (degree = degree,))...)
    condition!(m, γ - pfun(x) >= 0; kw...)
    @objective(m, Min, γ)
    optimize!(m)
    @test termination_status(m) == MOI.OPTIMAL
    return value(γ), stats(m), compiled(m).ir
end

passlog(ir) = join((r.summary for r in ir.log), " | ")

@testset "SymmetryBlocks: free, cyclic" begin
    for n in (5, 6)
        p(x) = -sum(x[i]^4 for i in 1:n) + 3 * sum(x[i] * x[mod1(i + 1, n)] for i in 1:n) +
               sum(x[i]^2 * x[mod1(i + 2, n)] for i in 1:n)
        γs, ss, irs = solve_min(n, p)
        γ0, s0, _ = solve_min(n, p; gens = SignedPerm[], passes = NOSYM)
        γa, _, _ = solve_min(n, p; passes = NOSYM)     # orbit rows with averaged monomial Gram blocks
        @test γa ≈ γ0 rtol = 1e-6
        @test γs ≈ γ0 rtol = 1e-6
        @test ss.max_block < s0.max_block
        @test ss.n_rows < s0.n_rows
        @test occursin("orbit representatives", passlog(irs))
    end
end

@testset "SymmetryBlocks: localiser and equality multipliers" begin
    n = 5
    p(x) = sum(x[i]^2 * x[mod1(i + 1, n)] for i in 1:n) + sum(x[i] * x[mod1(i + 2, n)] for i in 1:n)
    ball(x) = BasicSet(1 - sum(x[i]^2 for i in 1:n))
    γs, ss, _ = solve_min(n, p; on = ball, degree = 4)
    γ0, s0, _ = solve_min(n, p; on = ball, degree = 4, passes = NOSYM)
    @test γs ≈ γ0 rtol = 1e-6
    @test ss.max_block < s0.max_block
    sphere(x) = BasicSet(; eqs = [sum(x[i]^2 for i in 1:n) - 1])
    γs, ss, _ = solve_min(n, p; on = sphere, degree = 4)
    γ0, s0, _ = solve_min(n, p; on = sphere, degree = 4, passes = NOSYM)
    @test γs ≈ γ0 rtol = 1e-6
end

@testset "SymmetryBlocks: signed generators and skips" begin
    n = 4
    # x_i ↦ x_{i+1} with one sign flip per shift: g⁴ = −1, so odd-degree orbits are inconsistent
    g = SignedPerm([2, 3, 4, 1], [1, 1, 1, -1])
    # B ↦ −B under g, so B² is invariant; q is bounded above (−Σx⁴ dominates)
    B(x) = x[1] * x[2] - x[2] * x[3] + x[3] * x[4] + x[4] * x[1]
    q(x) = -sum(x[i]^4 for i in 1:4) - B(x)^2 + 3 * sum(x[i]^2 for i in 1:4) + B(x)^2 / 4
    γs, ss, irs = solve_min(n, q; gens = [g])
    γ0, _, _ = solve_min(n, q; gens = [g], passes = NOSYM)
    @test γs ≈ γ0 rtol = 1e-6
    # dihedral (non-abelian): isotypic blocks, result unchanged
    p5(x) = -sum(x[i]^4 for i in 1:5) + sum(x[i] * x[mod1(i + 1, 5)] for i in 1:5)
    γd, _, ird = solve_min(5, p5; gens = [shift(5), reflect(5)])
    γ0, _, _ = solve_min(5, p5; passes = NOSYM)
    @test γd ≈ γ0 rtol = 1e-6
    @test occursin("non-abelian isotypic", passlog(ird))
end
