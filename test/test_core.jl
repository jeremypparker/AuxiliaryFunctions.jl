# Unit tests: packed monomials, sparse polynomials, mod-p arithmetic.
using Test, AuxiliaryFunctions
const AF = AuxiliaryFunctions
using AuxiliaryFunctions: PackedMono, mono, degree, monomul, ModP, SPoly, rational_reconstruct

@testset "PackedMono" begin
    for B in (4, 8, 16)
        M = PackedMono{B}
        a = mono(M, 3, 1, 1)          # x1^2 x3
        b = mono(M, 2, 3)
        @test degree(a) == 3
        @test degree(mono(M)) == 0
        @test AF.indices(a) == [1, 1, 3]
        @test monomul(a, b) == mono(M, 1, 1, 2, 3, 3)
        @test AF.exponents(a) == [(1, 2), (3, 1)]
        @test AF.mulvar(b, 1) == mono(M, 1, 2, 3)
        @test AF.divides(mono(M, 1, 3), a)
        @test !AF.divides(mono(M, 2), a)
        @test AF.quotient(a, mono(M, 1)) == mono(M, 1, 3)
        # sub-multisets of x1^2 x3: 1, x1, x1^2, x3, x1x3, x1^2x3
        @test length(collect(AF.submonos(a))) == 6
        @test AF.maxdegree(M) == 128 ÷ B
    end
    M = PackedMono{8}
    @test_throws ArgumentError mono(M, 256)
    @test_throws ArgumentError mono(PackedMono{16}, (1 for _ in 1:9)...)
    @test AF.repack(PackedMono{16}, mono(M, 2, 5, 5)) == mono(PackedMono{16}, 2, 5, 5)
end

@testset "ModP" begin
    p = AF.MODP
    a = ModP(123456789); b = ModP(-5)
    @test (a * inv(a)) == one(ModP)
    @test b + ModP(5) == zero(ModP)
    @test ModP(3 // 7) * ModP(7) == ModP(3)
    @test ModP(big(2)^100) == ModP(2)^100
    # rational reconstruction
    for q in (3 // 7, -22 // 5, 1 // 1_000_003, 0 // 1, -1 // 30)
        @test rational_reconstruct(ModP(q)) == q
    end
end

@testset "SPoly arithmetic" begin
    M = PackedMono{16}
    T = Rational{Int}
    p = SPoly{T,16}(Dict(mono(M, 1) => 1 // 1, mono(M, 2) => 2 // 1))
    q = SPoly{T,16}(Dict(mono(M, 1) => -1 // 1, mono(M) => 3 // 1))
    s = p + q
    @test s[mono(M, 1)] == 0
    @test length(s) == 2                 # exact cancellation drops the zero
    pq = p * q
    @test pq[mono(M, 1, 1)] == -1
    @test pq[mono(M, 1, 2)] == -2
    @test pq[mono(M, 1)] == 3
    @test AF.evaluate(pq, [2.0, 5.0]) ≈ (2 + 10) * (-2 + 3)
end

@testset "Known polynomials (user layer)" begin
    m = AF.AuxProblem()
    x = AF.add_variables!(m, 3, :x)
    p = (x[1] + 2x[2])^2 - x[3] // 3
    @test p isa AF.KnownPoly
    @test AF.degree(p) == 2
    @test AF.evaluate(p, [1, 1, 3]) == 9 - 1
    E = sum(xi^2 for xi in x) / 2
    @test AF.evaluate(E, [1, 2, 3]) == 7
    @test AF.evaluate(x[1] * 0.5, [3, 0, 0]) == 3 // 2   # floats convert exactly
end
