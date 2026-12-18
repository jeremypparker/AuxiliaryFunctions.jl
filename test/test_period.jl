# Unit tests: quad(a, Q), Parameter bilinear terms, forced zeros (exact face
# bases in Q(√s)), Gram margin, quasiconvex parameter search, a-posteriori check.
using Test, AuxiliaryFunctions, JuMP, LinearAlgebra
import MosekTools
const AF = AuxiliaryFunctions

mosek() = optimizer_with_attributes(MosekTools.Optimizer, "QUIET" => true, "MSK_IPAR_NUM_THREADS" => 2)

# scaled Lorenz of Parker–Goluskin (x/25, t/3)
slorenz() = PolyDynamics(3) do x
    [30x[2] - 30x[1], 84x[1] - 75x[1] * x[3] - 3x[2], 75x[1] * x[2] - 8x[3]]
end

@testset "quad(a, Q): exact columns" begin
    m = AuxModel()
    x = state!(m, slorenz())
    @variable(m, Q[1:2, 1:2], PSD)
    e = quad([x[1], x[2]^2], Q)
    @test e isa AF.AuxAffine
    condition!(m, e >= 0)
    ir = AF.build_ir(AF.aux(m), Rational{Int}, AF.PackedMono{16})
    c = ir.conditions[1]
    M = AF.PackedMono{16}
    rowid = Dict(mm => i for (i, mm) in enumerate(c.monos))
    col(v) = c.C[:, findfirst(==(v), ir.dec.jumpvar)]
    @test col(Q[1, 2])[rowid[AF.mono(M, 1, 2, 2)]] == 2       # 2·x1·x2²
    @test col(Q[1, 1])[rowid[AF.mono(M, 1, 1)]] == 1
    @test col(Q[2, 2])[rowid[AF.mono(M, 2, 2, 2, 2)]] == 1
    # quad of operator expressions on known polynomials: Lie(x1) = 30x2 − 30x1
    m = AuxModel()
    x = state!(m, slorenz())
    @variable(m, q[1:1, 1:1], PSD)
    condition!(m, quad([Lie(x[1])], q) >= 0)
    ir = AF.build_ir(AF.aux(m), Rational{Int}, AF.PackedMono{16})
    c = ir.conditions[1]
    rowid = Dict(mm => i for (i, mm) in enumerate(c.monos))
    j = findfirst(==(q[1, 1]), ir.dec.jumpvar)
    @test c.C[rowid[AF.mono(M, 1, 2)], j] == -1800
    @test c.C[rowid[AF.mono(M, 2, 2)], j] == 900
    @test AF.estimate_degree(AF.aux(m)) >= 2
end

@testset "Parameter × decision expression (bilinear coupling)" begin
    m = AuxModel(mosek())
    x = state!(m, PolyDynamics(1) do x
        [-x[1]]
    end)
    set_passes!(m, [Cancellation(), GramBasis(), SignBlocks()])     # no state scaling: t in original units
    @variable(m, q[1:1, 1:1], PSD)
    @variable(m, β in Parameter(3.0))
    e = β * quad([x[1]], q) - quad([Lie(x[1])], q)
    @test e isa AF.AuxAffine
    @test length(AF.bilinear_couplings(m)) == 1
    @test AF.bilinear_couplings(m)[1].monotone        # β multiplies a Gram form of a PSD matrix
    condition!(m, e >= 0)
    @constraint(m, tr(q) == 1)
    t = gram_margin!(m; cap = 10.0)
    @objective(m, Max, t)
    optimize!(m)
    @test value(t) ≈ 2 atol = 1e-6                    # σ = (β − 1)·q·x², q = 1
    set_parameter_value(β, 0.5)
    optimize!(m)                                      # no rebuild: coupling coefficients updated
    @test value(t) ≈ -0.5 atol = 1e-6
    r = minimize_parameter!(m, β, t; lo = 0.25, hi = 4.0, rtol = 1e-6)
    @test r.value ≈ 1 rtol = 1e-4
    @test r.value >= 1 - 1e-9
    @test r.nsolves < 30
end

@testset "forced zeros: Lorenz equilibria in Q(√2)" begin
    pts = AF.find_equilibria(slorenz())
    @test length(pts) == 3
    @test any(p -> all(iszero, p), pts)
    s2 = AF.QExt(0, 1, 2)                              # √2
    @test any(p -> p[1] == 6 * s2 / 25 && p[2] == p[1] && p[3] == AF.QExt(27 // 25), pts)
    @test any(p -> p[1] == -6 * s2 / 25, pts)
    # exact arithmetic in Q(√2)
    @test s2 * s2 == AF.QExt(2)
    @test inv(1 + s2) * (1 + s2) == AF.QExt(1)
end

"Period model of Parker–Goluskin at a small degree (w = all monomials ≤ 2, V quartic)."
function small_period_model(B0; fz = true, passes = nothing)
    m = AuxModel(mosek())
    x = state!(m, slorenz())
    symmetry!(m, [-1, -1, 1])
    fz && forced_zeros!(m, Equilibria())
    passes === nothing || set_passes!(m, passes)
    we = [x[3], x[1]^2, x[1] * x[2], x[2]^2, x[3]^2]
    wo = [x[1], x[2], x[1] * x[3], x[2] * x[3]]
    ge = [Lie(w) for w in we]; go = [Lie(w) for w in wo]
    @variable(m, Qe[1:5, 1:5], PSD)
    @variable(m, Qo[1:4, 1:4], PSD)
    @variable(m, B in Parameter(B0))
    V = auxfunction!(m, :V, Poly(x; deg = 1:4))
    condition!(m, B * (quad(ge, Qe) + quad(go, Qo)) - quad(Lie.(ge), Qe) - quad(Lie.(go), Qo) + Lie(V) >= 0;
        degree = 6, name = "period")
    @constraint(m, tr(Qe) + tr(Qo) == 1)
    t = gram_margin!(m; cap = 1.0)
    @objective(m, Max, t)
    return m, B, t
end

@testset "forced-zero faces: exact restriction, dependent rows dropped" begin
    m, B, t = small_period_model(3000.0)
    compile!(m)
    ir = compiled(m).ir
    rec = only(r for r in ir.log if r.pass == "ForcedZeros")
    @test rec.data[:npoints] == 3
    c = ir.conditions[1]
    @test count(b -> b.F !== nothing, c.blocks) == 2
    # every face basis vector vanishes exactly at every forced zero
    for b in c.blocks
        b.F === nothing && continue
        @test size(b.F, 1) == length(b.basis) - 1
        for p in rec.data[:points]
            vals = [AF.evalmono(mm, p) for mm in b.basis]
            for k in 1:size(b.F, 1)
                @test iszero(sum(AF.QExt(b.F[k, j]) * vals[j] for j in eachindex(vals)))
            end
        end
    end
    @test stats(m).n_dropped >= 1          # the evaluation functional at the equilibria is a dependency
    # without hints nothing is restricted
    m2, _, _ = small_period_model(3000.0; fz = false)
    compile!(m2)
    @test all(b -> b.F === nothing, compiled(m2).ir.conditions[1].blocks)
end

@testset "ParamFaces: exposing vector from eliminated rows" begin
    # 1-D: ẋ = −x, condition −quad([x²], Q) + quad([x], P) ≥ 0 with degree cap 2: the x⁴ row is
    # eliminated, −Q₁₁ = 0 exposes Q ⪰ 0 ⇒ Q = 0 (face of dimension 0)
    m = AuxModel(mosek())
    x = state!(m, PolyDynamics(1) do x
        [-x[1]]
    end)
    @variable(m, Q[1:2, 1:2], PSD)
    @variable(m, γ)
    condition!(m, γ * x[1]^2 - quad([x[1], x[1]^2], Q) >= 0; degree = 2)
    @constraint(m, Q[1, 1] == 1)
    @objective(m, Min, γ)
    ir = compile_ir(m)
    rec = only(r for r in ir.log if r.pass == "ParamFaces")
    @test rec.data[:faces] == [(2, 1)]
    optimize!(m)
    @test termination_status(m) == MOI.OPTIMAL
    @test value(γ) ≈ 1 atol = 1e-6
    @test abs(value(Q[2, 2])) < 1e-8
end

@testset "a-posteriori check" begin
    m, B, t = small_period_model(3000.0)
    optimize!(m)
    chk = check_certificate(m)
    @test haskey(chk, :screened) && haskey(chk, :coverage) && haskey(chk, :resid_inf) && haskey(chk, :min_eig_gram) && haskey(chk, :min_eig_param)
    has_values(m) && @test chk.screened == (chk.min_eig_gram > 0 && chk.absorb_ratio < 1 && isempty(chk.notes))
    has_values(m) && @test chk.coverage.checked == chk.coverage.total == 1
    set_parameter_value(B, 1.0)            # far below any period threshold
    optimize!(m)
    @test !check_certificate(m).screened
end
