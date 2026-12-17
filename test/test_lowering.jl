# Unit tests: native lowering on small problems with known answers.
using Test, AuxiliaryFunctions, JuMP
import Clarabel
const AF = AuxiliaryFunctions

quiet_clarabel() = optimizer_with_attributes(Clarabel.Optimizer, "verbose" => false)
static_dyn(n) = PolyDynamics(n) do x
    [0 * x[i] for i in 1:n]
end

@testset "lowering: global SOS" begin
    # min γ s.t. x⁴ − 3x² + γ ≥ 0  →  γ* = 9/4
    m = AuxModel(quiet_clarabel())
    x = state!(m, static_dyn(1))
    @variable(m, γ)
    condition!(m, x[1]^4 - 3x[1]^2 + γ >= 0)
    @objective(m, Min, γ)
    optimize!(m)
    @test termination_status(m) == MOI.OPTIMAL
    @test value(γ) ≈ 9 / 4 atol = 1e-6
    s = stats(m)
    @test s.max_block == 2          # Newton basis {1, x, x²} splits by parity into {1, x²}, {x}
    @test s.n_scalar_blocks == 1
end

@testset "lowering: Putinar on an interval" begin
    # min γ s.t. γ − x ≥ 0 on {1 − x² ≥ 0}  →  γ* = 1
    m = AuxModel(quiet_clarabel())
    x = state!(m, static_dyn(1))
    @variable(m, γ)
    condition!(m, γ - x[1] >= 0; on = BasicSet(1 - x[1]^2), degree = 2)
    @objective(m, Min, γ)
    optimize!(m)
    @test value(γ) ≈ 1 atol = 1e-6
    # equality constraint as a free multiplier: γ − x ≥ 0 on {x² = 1} → γ* = 1
    m = AuxModel(quiet_clarabel())
    x = state!(m, static_dyn(1))
    @variable(m, γ)
    condition!(m, γ - x[1] >= 0; on = BasicSet(; eqs = [x[1]^2 - 1]), degree = 2)
    @objective(m, Min, γ)
    optimize!(m)
    @test value(γ) ≈ 1 atol = 1e-6
end

@testset "lowering: dependent rows and value recovery" begin
    # Two identical conditions plus an equality: rows stay consistent.
    m = AuxModel(quiet_clarabel())
    x = state!(m, static_dyn(2))
    V = auxfunction!(m, :V, Poly(x; deg = 2))
    @variable(m, γ)
    condition!(m, V - x[1]^2 - x[2]^2 == 0)            # forces V = x1² + x2²
    condition!(m, γ + V - 2x[1] >= 0)                   # min γ: γ ≥ max(2x − x²) = 1
    @objective(m, Min, γ)
    optimize!(m)
    @test value(γ) ≈ 1 atol = 1e-6
    Vv = value(V)
    @test Vv([1.0, 2.0]) ≈ 5 atol = 1e-6
    # V was fully determined by the equality: no free V decisions remain
    @test stats(m).n_reduced == 1
end

@testset "lowering: rational overflow falls back to BigInt" begin
    m = AuxModel(quiet_clarabel())
    x = state!(m, static_dyn(1))
    @variable(m, γ)
    c = big(2)^63 // (big(2)^63 - 1)          # ≈ 1, but not representable in Rational{Int}
    condition!(m, c * x[1]^2 + c * x[1] + γ >= 0)
    @objective(m, Min, γ)
    optimize!(m)
    @test value(γ) ≈ 1 / 4 atol = 1e-6
    @test stats(m).coefftype == Rational{BigInt}
end
