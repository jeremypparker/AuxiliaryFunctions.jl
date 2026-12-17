# Unit tests: dynamics objects and operator kernels.
using Test, AuxiliaryFunctions
const AF = AuxiliaryFunctions
using AuxiliaryFunctions: PackedMono, SPoly, mono, to_kernel, lie, apply_op, DtKernel, SubstKernel, evaluate

lorenz_poly() = PolyDynamics(3) do x
    σ, ρ, β = 10, 28, 8 // 3
    [σ * (x[2] - x[1]), x[1] * (ρ - x[3]) - x[2], x[1] * x[2] - β * x[3]]
end

function lorenz96(n, F)
    B = Tuple{Int,Int,Int,Int}[]
    for i in 1:n
        ip1 = mod1(i + 1, n); im1 = mod1(i - 1, n); im2 = mod1(i - 2, n)
        push!(B, (i, ip1, im1, 1), (i, im2, im1, -1))
    end
    return QuadraticDynamics(fill(F, n), -Matrix(1I, n, n), B)
end
using LinearAlgebra

function numgrad(p, x; h = 1e-6)
    g = zeros(length(x))
    for i in eachindex(x)
        e = zeros(length(x)); e[i] = h
        g[i] = (evaluate(p, x .+ e) - evaluate(p, x .- e)) / 2h
    end
    return g
end

@testset "Lie kernels" begin
    T = Rational{Int}
    M = PackedMono{16}
    # Lorenz: Lie(V) = ∇V·f at random points, for a random polynomial V
    dyn = lorenz_poly()
    K = to_kernel(dyn, T, M)
    V = SPoly{T,16}()
    for (c, idx) in ((3, (1, 1)), (-2, (2, 3)), (5, (3,)), (1, (1, 2, 2, 3)), (7, ()))
        AF.addto!(V.terms, mono(M, idx...), T(c))
    end
    LV = lie(K, V)
    f(x) = [10 * (x[2] - x[1]), x[1] * (28 - x[3]) - x[2], x[1] * x[2] - 8 / 3 * x[3]]
    for _ in 1:5
        x = randn(3)
        @test evaluate(LV, x) ≈ numgrad(V, x)' * f(x) rtol = 1e-6
    end
    # Lorenz-96: QuadraticDynamics and PolyDynamics agree, energy is conserved by the advection
    n = 7
    q = lorenz96(n, 8)
    pd = PolyDynamics(n) do x
        [(x[mod1(i + 1, n)] - x[mod1(i - 2, n)]) * x[mod1(i - 1, n)] - x[i] + 8 for i in 1:n]
    end
    Kq = to_kernel(q, T, M); Kp = to_kernel(pd, T, M)
    E = SPoly{T,16}(Dict(mono(M, i, i) => T(1) for i in 1:n))
    @test lie(Kq, E) == lie(Kp, E)
    LE = lie(Kq, E)
    @test AF.degree(LE) == 2                          # cubic terms cancel exactly
    @test LE[mono(M, 1, 1)] == -2 && LE[mono(M, 1)] == 16
    # exact cancellation in ModP and Float64-free
    Kmod = to_kernel(q, AF.ModP, M)
    Emod = AF.convert_poly(SPoly{AF.ModP,16}, E)
    @test AF.degree(lie(Kmod, Emod)) == 2
    @test AF.ntriads(q) == 2n
end

@testset "∂t, substitution, widths" begin
    T = Rational{Int}
    for B in (4, 8, 16)
        M = PackedMono{B}
        p = SPoly{T,B}(Dict(mono(M, 4, 4, 1) => T(3), mono(M, 4) => T(2), mono(M, 2) => T(1)))   # 3 t² x1 + 2t + x2 (t = var 4)
        dp = apply_op(DtKernel(4), p)
        @test dp == SPoly{T,B}(Dict(mono(M, 4, 1) => T(6), mono(M) => T(2)))
        sp = apply_op(SubstKernel{T}(4, T(1 // 2)), p)
        @test sp == SPoly{T,B}(Dict(mono(M, 1) => T(3 // 4), mono(M) => T(1), mono(M, 2) => T(1)))
    end
    # high degree needs narrow slots
    M = PackedMono{4}
    m = mono(M, (1 for _ in 1:20)...)
    @test AF.degree(m) == 20
    K = to_kernel(lorenz_poly(), Rational{Int}, M)
    LV = lie(K, SPoly{Rational{Int},4}(m, 1 // 1))
    @test LV[mono(M, (1 for _ in 1:19)..., 2)] == 200      # 20·σ·x1^19·x2
end

@testset "signed permutations" begin
    T = Rational{Int}; M = PackedMono{16}
    g = SignSymmetry([-1, -1, 1])
    p = SPoly{T,16}(Dict(mono(M, 1, 2) => T(1), mono(M, 1) => T(1)))
    @test AF.act(g, p) == SPoly{T,16}(Dict(mono(M, 1, 2) => T(1), mono(M, 1) => T(-1)))
    @test AF.reynolds([g], p) == SPoly{T,16}(Dict(mono(M, 1, 2) => T(1)))
    # cyclic shift on 4 variables: orbit sum of x1^2
    c = SignedPerm([2, 3, 4, 1], [1, 1, 1, 1])
    r = AF.reynolds([c], SPoly{T,16}(mono(M, 1, 1), T(1)))
    @test length(r) == 4 && all(v == 1 // 4 for (_, v) in r)
end
