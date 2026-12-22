# Unit tests: modelling layer and IR construction (no solver).
using Test, AuxiliaryFunctions, JuMP
const AF = AuxiliaryFunctions

lorenz_dyn() = PolyDynamics(3) do x
    σ, ρ, β = 10, 28, 8 // 3
    [σ * (x[2] - x[1]), x[1] * (ρ - x[3]) - x[2], x[1] * x[2] - β * x[3]]
end

@testset "modelling layer" begin
    m = AuxModel()
    x = state!(m, lorenz_dyn())
    @test length(x) == 3 && x[3] isa AF.AuxVar
    V = auxfunction!(m, :V, Poly(x; deg = 2))
    @variable(m, B)
    e = B - x[3] - Lie(V)
    @test e isa AF.AuxAffine
    c = condition!(m, e >= 0)
    @test c isa AF.AuxConditionRef
    @test length(AF.aux(m).conditions) == 1
    @test AF.ansatz_length(Poly(x; deg = 2)) == 10
    @test AF.ansatz_length(Poly(x; deg = 1:2) ⊕ Span(x[1]^4)) == 10
    # macros
    m2 = AuxModel()
    @state m2 y lorenz_dyn()
    @auxfunction m2 W Poly(y; deg = 2)
    @variable(m2, U)
    @condition m2 U - y[3] - Lie(W) ≥ 0
    @condition(m2, U - Lie(W) >= 0, on = Ball(y, 50))
    @test length(AF.aux(m2).conditions) == 2
    @test AF.aux(m2).conditions[2].set isa BasicSet
end

@testset "IR: exact columns" begin
    m = AuxModel()
    x = state!(m, lorenz_dyn())
    V = auxfunction!(m, :V, Poly(x; deg = 2))
    @variable(m, B)
    condition!(m, B - x[3] - Lie(V) >= 0)
    ir = AF.build_ir(AF.aux(m), Rational{Int}, AF.PackedMono{16}; top_kernel = false)
    c = ir.conditions[1]
    @test size(c.C, 2) == 1 + 10 + 1            # one, 10 V coefficients, B
    # the column of V's x1² element is -Lie(x1²) = -2x1·10(x2-x1)
    M = AF.PackedMono{16}
    fn = ir.functions[1]
    k = findfirst(el -> AF.element_poly(fn.table, el) == AF.SPoly{Rational{Int},16}(AF.mono(M, 1, 1), 1 // 1), eachindex(fn.table.elements))
    col = c.C[:, fn.coords[k]]
    rowid = Dict(mm => i for (i, mm) in enumerate(c.monos))
    @test col[rowid[AF.mono(M, 1, 1)]] == 20
    @test col[rowid[AF.mono(M, 1, 2)]] == -20
    @test count(!iszero, col) == 2
end

@testset "IR: cancellation pass finds Lorenz invariants" begin
    m = AuxModel()
    x = state!(m, lorenz_dyn())
    V = auxfunction!(m, :V, Poly(x; deg = 2))
    @variable(m, B)
    condition!(m, B - x[3] - Lie(V) >= 0)
    ir = AF.build_ir(AF.aux(m), Rational{Int}, AF.PackedMono{16}; top_kernel = false)
    run_pass!(Cancellation(), ir)
    # 10 V coefficients + B; cubic rows force V₂ ∈ span{x², y²+z²}: 4 constraints; the constant is free
    @test AF.nreduced(ir) == 11 - 5               # the unused V constant is fixed to 0 as well
end

@testset "IR: symmetry reduction" begin
    m = AuxModel()
    x = state!(m, lorenz_dyn())
    symmetry!(m, [-1, -1, 1])
    V = auxfunction!(m, :V, Poly(x; deg = 2))
    @variable(m, B)
    condition!(m, B - x[3] - Lie(V) >= 0)
    ir = AF.build_ir(AF.aux(m), Rational{Int}, AF.PackedMono{16}; top_kernel = false)
    # invariant monomials of degree ≤ 2 under (x,y,z) ↦ (−x,−y,z): 1, z, x², xy, y², z²
    @test length(ir.functions[1].coords) == 6
    run_pass!(CheckSymmetry(), ir)
    # a wrong symmetry is rejected
    m2 = AuxModel()
    y = state!(m2, lorenz_dyn())
    symmetry!(m2, [1, -1, 1])
    W = auxfunction!(m2, :W, Poly(y; deg = 2))
    condition!(m2, 1 - Lie(W) >= 0)
    ir2 = AF.build_ir(AF.aux(m2), Rational{Int}, AF.PackedMono{16})
    @test_throws ArgumentError run_pass!(CheckSymmetry(), ir2)
end

@testset "Gram bases and sign blocks" begin
    M = AF.PackedMono{16}
    # Motzkin-like support: x⁴y² + x²y⁴ + 1 - 3x²y²: Newton basis {1, xy, x²y, xy²}
    S = [AF.mono(M, 1, 1, 1, 1, 2, 2), AF.mono(M, 1, 1, 2, 2, 2, 2), AF.mono(M), AF.mono(M, 1, 1, 2, 2)]
    basis, _ = AF.newton_basis(M, S)
    @test Set(basis) == Set([AF.mono(M), AF.mono(M, 1, 2), AF.mono(M, 1, 1, 2), AF.mono(M, 1, 2, 2)])
    # Lorenz with symmetry: blocks {1, z} and {x, y}
    m = AuxModel()
    x = state!(m, lorenz_dyn())
    symmetry!(m, [-1, -1, 1])
    V = auxfunction!(m, :V, Poly(x; deg = 2))
    @variable(m, B)
    condition!(m, B - x[3] - Lie(V) >= 0)
    ir = compile_ir(m)
    sizes = sort([length(b.basis) for b in ir.conditions[1].blocks])
    @test sizes == [2, 2]
end
