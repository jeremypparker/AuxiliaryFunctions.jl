# Soundness regressions from the independent review (report 28 §A3): mod-p row dropping,
# conjugate forced zeros, coverage of check_certificate.
using Test, AuxiliaryFunctions, JuMP, LinearAlgebra, SparseArrays
import MosekTools
const AF = AuxiliaryFunctions

smosek() = optimizer_with_attributes(MosekTools.Optimizer, "QUIET" => true, "MSK_IPAR_NUM_THREADS" => 2)

@testset "mod-p dependent rows are not dropped unchecked" begin
    # rows (1, 1) and (1, 1 + P) agree modulo P = 2^61 − 1 but are rationally independent:
    # (constants 1 and 1 + P too):  a + b = 1, a + (1 + P)·b = 1 + P  ⇒  b = 1, a = 0
    P = Int(AF.MODP)
    m = AuxModel(smosek())
    x = state!(m, PolyDynamics(1) do x
        [-x[1]]
    end)
    set_passes!(m, AbstractPass[])                  # no exact Cancellation: the rows reach the lowering
    @variable(m, -1 <= a <= 3)
    @variable(m, -1 <= b <= 3)
    condition!(m, (a + b - 1) * x[1] + (a + (1 + P) * b - (1 + P)) * x[1]^3 == 0)
    @objective(m, Min, b)
    optimize!(m)
    @test termination_status(m) == MOI.OPTIMAL
    @test value(a) ≈ 0 atol = 1e-6                  # dropping the second row gives a = 2, b = −1
    @test value(b) ≈ 1 atol = 1e-6
    @test AF.dropped_rows_ok(m)
end

@testset "forced zeros: conjugate outside the domain, localiser positivity" begin
    # ẋ = 2 − x²: equilibria ±√2, domain x ≥ 0 contains only √2. A rational face basis vanishing
    # at √2 vanishes at −√2 as well, which the domain does not justify: the zero must be skipped.
    m = AuxModel(smosek())
    x = state!(m, PolyDynamics(1) do x
        [2 - x[1]^2]
    end)
    forced_zeros!(m, Equilibria())
    V = auxfunction!(m, :V, Poly(x; deg = 1:3))
    @variable(m, γ)
    condition!(m, γ * (x[1]^2 - 2)^2 + Lie(V) >= 0; on = BasicSet(x[1]))
    ir = compile_ir(m)
    rec = only(r for r in ir.log if r.pass == "ForcedZeros")
    @test get(rec.data, :skipped_conj, 0) >= 1
    mns2 = [-AF.QExt(Rational{BigInt}(0), Rational{BigInt}(1), big(2))]    # −√2
    for b in ir.conditions[1].blocks
        b.F === nothing && continue
        vals = [AF.evalmono(mm, mns2) for mm in b.basis]
        @test any(k -> !iszero(sum(AF.QExt(b.F[k, j]) * vals[j] for j in eachindex(vals))), 1:size(b.F, 1))
    end
    # a zero on the boundary of the localiser (x = 0 for g = x) restricts σ₀ only, never σ₁
    m = AuxModel(smosek())
    x = state!(m, PolyDynamics(1) do x
        [-x[1]]
    end)
    forced_zeros!(m, Equilibria())
    V = auxfunction!(m, :V, Poly(x; deg = 1:3))
    @variable(m, γ)
    condition!(m, γ * x[1]^2 + Lie(V) >= 0; on = BasicSet(x[1]))
    ir = compile_ir(m)
    @test all(b -> b.localiser == 0 || b.F === nothing, ir.conditions[1].blocks)
end

@testset "check_certificate: coverage and one joint correction" begin
    # a supported condition and one with an equality multiplier (not covered by the screen)
    m = AuxModel(smosek())
    x = state!(m, PolyDynamics(1) do x
        [-x[1]]
    end)
    set_passes!(m, [Cancellation(), GramBasis()])      # keep the equality and its multiplier
    V = auxfunction!(m, :V, Poly(x; deg = 2:2))
    condition!(m, 1 + x[1]^2 - Lie(V) >= 0; name = "plain")                  # (1 + 2v)x² + 1
    condition!(m, 2 + Lie(V) >= 0; on = BasicSet(; eqs = [x[1]^2 - 1]), name = "sphere")
    optimize!(m)
    @test termination_status(m) == MOI.OPTIMAL
    chk = check_certificate(m)
    @test chk.coverage.total == 2 && chk.coverage.checked == 1
    @test any(occursin("sphere", s) for s in chk.coverage.skipped)
    @test !chk.screened                                # a skipped condition is never screened
    # shared V: two conditions each correctable alone (v = ε, resp. v = 0) are not jointly
    ε = 1e-3
    L = sparse([1, 2], [1, 1], [1.0, 1.0], 2, 1)       # rows: cond 1 (Δv = ε), cond 2 (Δv = 0); one shared v
    un1, _ = AF._joint_correction(L[1:1, :], [ε])
    un2, _ = AF._joint_correction(L[2:2, :], [0.0])
    @test un1 < 1e-12 && un2 < 1e-12                   # per-condition: both "absorbable"
    unj, _ = AF._joint_correction(L, [ε, 0.0])
    @test unj ≈ ε / 2 rtol = 1e-6                      # jointly: v cannot equal both
end
