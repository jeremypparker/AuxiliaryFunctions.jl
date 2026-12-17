# Unit tests: fibres (Tangent, Compound on the projective sphere), growth,
# homogeneous ansätze, the Homogenise pass (sphere multiplier removed exactly)
# and the IdealReduce pass (normal forms instead of free multipliers).
using Test, AuxiliaryFunctions, JuMP, MosekTools, LinearAlgebra
const AF = AuxiliaryFunctions

lorenz_dyn() = PolyDynamics(3) do x
    σ, ρ, β = 10, 28, 8 // 3
    [σ * (x[2] - x[1]), x[1] * (ρ - x[3]) - x[2], x[1] * x[2] - β * x[3]]
end
kp(p) = AF.KnownPoly(p)
P(terms) = polynomial(terms)

@testset "fibres: compound matrices" begin
    m = AuxModel()
    x = state!(m, lorenz_dyn())
    z = fibre!(m, Compound(x, 1); domain = ProjectiveSphere(), name = :z)
    @test length(z) == 3 && z[1].index == 4
    sp = AF.fibre_spec(AF.aux(m), z)
    # A = Df for k = 1
    @test sp.A[1, 1] == kp(-10) && sp.A[1, 2] == kp(10)
    @test sp.A[2, 1] == kp(28 - x[3]) && sp.A[2, 3] == kp(-x[1])
    @test sp.A[3, 1] == kp(x[2]) && sp.A[3, 3] == kp(-8 // 3)
    # growth(z) = zᵀ Df z
    a = growth(z)
    expected = AF.KnownPoly(0)
    for i in 1:3, j in 1:3
        expected = expected + z[i] * sp.A[i, j] * z[j]
    end
    @test a == expected
    # k = 2: trace of the additive compound is (n−1)·tr(Df); entries match the
    # sign convention A^[k] e_J = Σ e_{j1}∧…∧A e_{jr}∧…
    m2 = AuxModel()
    x2 = state!(m2, lorenz_dyn())
    w = fibre!(m2, Compound(x2, 2); domain = ProjectiveSphere(), name = :w)
    sp2 = AF.fibre_spec(AF.aux(m2), w)
    @test length(w) == 3
    @test sp2.A[1, 1] + sp2.A[2, 2] + sp2.A[3, 3] == kp(2 * (-10 - 1 - 8 // 3))
    # subsets (12, 13, 23): entry (12, 13) = (−1)^{pos(2 in 12)+pos(3 in 13)} Df[2,3] = Df[2,3] = −x1
    @test sp2.A[1, 2] == kp(-x2[1])
    # entry (12, 23) replaces 1 by 3? no: I = {1,2}, J = {2,3}: i = 1, j = 3, sign (−1)^{1+2} → −Df[1,3] = 0
    @test sp2.A[1, 3] == kp(0)
    # entry (13, 23): i = 1, j = 2: (−1)^{1+1} Df[1,2] = 10
    @test sp2.A[2, 3] == kp(10)
end

@testset "fibres: Lie uses the projected field on the sphere" begin
    m = AuxModel()
    x = state!(m, lorenz_dyn())
    z = fibre!(m, Compound(x, 1); domain = ProjectiveSphere())
    p = AF.aux(m)
    D = AF.lie_dynamics(p)
    @test AF.nstates(D) == 6
    a = growth(z).p
    sp = AF.fibre_spec(p, z)
    # ż_i = (A z)_i − a z_i
    Az1 = (sp.A[1, 1] * z[1] + sp.A[1, 2] * z[2] + sp.A[1, 3] * z[3]).p
    @test AF.component(D, 4) == Az1 - a * kp(z[1]).p
    # state components unchanged
    @test AF.component(D, 1) == AF.component(lorenz_dyn(), 1)
    # linear fibre: ẇ = Df w
    m2 = AuxModel()
    y = state!(m2, lorenz_dyn())
    w = fibre!(m2, Tangent(y); name = :w)
    D2 = AF.lie_dynamics(AF.aux(m2))
    sp2 = AF.fibre_spec(AF.aux(m2), w)
    @test AF.component(D2, 6) == (sp2.A[3, 1] * w[1] + sp2.A[3, 2] * w[2] + sp2.A[3, 3] * w[3]).p
    @test_throws ArgumentError growth(w)          # growth needs a projective fibre
    # @fibre macro
    m3 = AuxModel()
    @state m3 u lorenz_dyn()
    @fibre m3 v = Compound(u, 1) domain = ProjectiveSphere()
    @test length(v) == 3 && v[1].name == "v[1]"
end

@testset "fibres: ansätze and domains" begin
    m = AuxModel()
    x = state!(m, lorenz_dyn())
    z = fibre!(m, Compound(x, 1); domain = ProjectiveSphere())
    @test AF.ansatz_length(Homogeneous(z, 2)) == 6
    @test AF.ansatz_length(Even(z; deg = 4)) == 1 + 6 + 15
    A = Poly(x; deg = 2) ⊗ Homogeneous(z, 2) / q(z)
    @test AF.ansatz_length(A) == 60
    @test AF.ansatz_degree(A) == 4
    # division by q^r requires z-homogeneous elements of degree 2r
    V = auxfunction!(m, :V, Poly(x; deg = 1) ⊗ Even(z; deg = 2) / q(z))
    @variable(m, B)
    condition!(m, B - growth(z) - Lie(V) >= 0; on = Ball(x, 40; center = [0, 0, 38]) × fibre_domain(z))
    @test_throws ArgumentError compile_ir(m)
    S = Ball(x, 40; center = [0, 0, 38]) × fibre_domain(z)
    @test length(S.eqs) == 1 && length(S.ineqs) == 1
    @test (FreeSet() × fibre_domain(z)).eqs[1] == 1 - (z[1]^2 + z[2]^2 + z[3]^2)
end

@testset "Forced dynamics" begin
    duff = Forced(2, 1) do x, s, c
        [x[2], x[1] - x[1]^3 - x[2] / 5 + 3 // 10 * c]
    end
    @test AF.nstates(duff) == 4
    m = AuxModel()
    x = state!(m, duff)
    @test AF.component(duff, 3) == kp(x[4]).p
    @test AF.component(duff, 4) == (-kp(x[3])).p
    @test forcing_circle(x).eqs[1] == x[3]^2 + x[4]^2 - 1
end

function lorenz_le_model(; dx = 2, passes = nothing)
    m = AuxModel(Mosek.Optimizer)
    set_silent(m)
    x = state!(m, lorenz_dyn())
    z = fibre!(m, Compound(x, 1); domain = ProjectiveSphere())
    passes === nothing || set_passes!(m, passes)
    V = auxfunction!(m, :V, Poly(x; deg = dx) ⊗ Homogeneous(z, 2) / q(z))
    @variable(m, B)
    condition!(m, B - growth(z) - Lie(V) >= 0; on = Ball(x, 40; center = [0, 0, 38]) × fibre_domain(z))
    @objective(m, Min, B)
    return m, x, z, B
end

@testset "Homogenise: the sphere multiplier is removed exactly" begin
    m, x, z, B = lorenz_le_model()
    ir = compile_ir(m)
    c = ir.conditions[1]
    @test isempty(c.equalities)                        # sphere gone
    @test c.info[:homogeneous].vars == [4, 5, 6]
    @test c.info[:homogeneous].degree == 4             # R = Bq² − a q − q DP + 2aP
    zdeg(mm) = count(>=(4), AF.indices(mm))
    @test all(r -> zdeg(c.monos[r]) == 4, AF.support_rows(c))
    @test all(b -> all(mm -> zdeg(mm) == 2, b.basis), c.blocks)   # z-quadratic Gram bases
    # the homogenised row of B is q²
    M = AF.monotype(ir)
    rowid = Dict(mm => i for (i, mm) in enumerate(c.monos))
    jB = findfirst(==(:scalar), ir.dec.kind)
    @test c.C[rowid[AF.mono(M, 4, 4, 5, 5)], jB] == 2
    @test c.C[rowid[AF.mono(M, 4, 4, 4, 4)], jB] == 1
end

@testset "IdealReduce: normal forms replace free multipliers" begin
    for (obs, val) in ((:s, 1.0), (:sc, 0.5))
        m = AuxModel(Mosek.Optimizer)
        set_silent(m)
        x = state!(m, Forced(1, 1) do y, s, c
            [-y[1]]
        end)
        @variable(m, γ)
        f = obs == :s ? x[2] : x[2] * x[3]
        condition!(m, γ - f >= 0; on = forcing_circle(x))
        @objective(m, Min, γ)
        optimize!(m)
        c = compiled(m).ir.conditions[1]
        @test all(isempty, c.eqmults)
        if obs == :s       # odd in (s, c): normal forms; x3² leads x2² + x3² − 1
            @test c.info[:ideal] == [1]
            @test all(b -> all(mm -> count(==(3), AF.indices(mm)) <= 1, b.basis), c.blocks)
        else               # even in (s, c): the circle is a sphere, so Homogenise removes it
            @test c.info[:homogeneous].vars == [2, 3] && isempty(c.equalities)
        end
        @test value(γ) ≈ val atol = 1e-6
    end
end

@testset "linear system: leading LE and sum of two" begin
    # ẋ = diag(1, −2, −3) x: the origin carries every invariant measure; M1 = 1, M2 = −1
    for (k, val) in ((1, 1.0), (2, -1.0))
        m = AuxModel(Mosek.Optimizer)
        set_silent(m)
        x = state!(m, PolyDynamics(3) do y
            [y[1], -2 * y[2], -3 * y[3]]
        end)
        z = fibre!(m, Compound(x, k); domain = ProjectiveSphere())
        V = auxfunction!(m, :V, Homogeneous(z, 2) / q(z))
        @variable(m, B)
        condition!(m, B - growth(z) - Lie(V) >= 0; on = FreeSet() × fibre_domain(z))
        @objective(m, Min, B)
        optimize!(m)
        @test termination_status(m) == MOI.OPTIMAL
        @test value(B) ≈ val atol = 1e-6
    end
end

@testset "Lorenz leading LE (dx = 2) via the homogeneous biform" begin
    m, x, z, B = lorenz_le_model(dx = 2)
    optimize!(m)
    @test termination_status(m) == MOI.OPTIMAL
    λ0 = (-11 + sqrt(1201)) / 2
    @test λ0 - 1e-5 <= value(B) <= λ0 + 1e-4
end
