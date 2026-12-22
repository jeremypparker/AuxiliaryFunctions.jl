using Test, AuxiliaryFunctions, JuMP, Random
import AuxiliaryFunctions as AF

function top_ring(n; cyclic = false)
    B = [(i, mod1(i - 1, n), mod1(i + j, n), a) for i in 1:n for (j, a) in ((1, 1), (-2, -1))]
    m = AuxModel()
    x = state!(m, QuadraticDynamics(fill(8, n), [(i, i, -1) for i in 1:n], B))
    cyclic && symmetry!(m, SignedPerm([mod1(i + 1, n) for i in 1:n], ones(Int, n)))
    V = auxfunction!(m, :V, Poly(x; deg = 1:2))
    @variable(m, b)
    observable = cyclic ? sum(t -> t^2, x) / n : x[1]^2
    condition!(m, b - observable - Lie(V) >= 0)
    return m
end

"Independent dense rational elimination for small test matrices."
function dense_rank(A)
    A = Matrix{Rational{BigInt}}(A)
    r = 0
    for j in axes(A, 2)
        p = findfirst(i -> !iszero(A[i, j]), r+1:size(A, 1))
        p === nothing && continue
        p += r
        r += 1
        A[r, :], A[p, :] = A[p, :], A[r, :]
        for k in r+1:size(A, 1)
            A[k, :] -= (A[k, j] / A[r, j]) * A[r, :]
        end
    end
    return r
end

@testset "kernel dimensions and images over the rationals" begin
    rng = MersenneTwister(51)
    for n in 2:4, d in (2, 4), trial in 1:4
        B = [(i, j, k, rand(rng, -2:2) // rand(rng, 1:4))
             for i in 1:n for j in 1:n for k in j:n if rand(rng, Bool)]
        m = AuxModel()
        x = state!(m, QuadraticDynamics(zeros(Int, n), nothing, B))
        V = auxfunction!(m, :V, Poly(x; deg = [d]))
        condition!(m, 1 - Lie(V) >= 0)
        full = compile_ir(m; top_kernel = false, passes = [])
        ir = compile_ir(m; passes = [])
        c = only(full.conditions)
        top = findall(m -> AF.degree(m) == d + 1, c.monos)
        r = dense_rank(c.C[top, 2:end])
        @test length(only(ir.functions).coords) == length(only(full.functions).coords) - r
        tab = only(ir.functions).table
        dyn = AF.to_kernel(AF.aux(m).dynamics, AF.coefftype(ir), AF.monotype(ir))
        for j in eachindex(tab.elements)
            @test iszero(AF.lie(dyn, AF.element_poly(tab, j)))
        end
    end
end

@testset "degree descent and parameter hypotheses" begin
    # The homogeneous rotation conserves the ball measure. After eliminating
    # the cubic, the quadratic and linear parts are independently forced zero.
    m = AuxModel()
    x = state!(m, PolyDynamics(3) do y
        [-y[2] * y[3], y[1] * y[3], 0]
    end)
    V = auxfunction!(m, :V, Poly(x; deg = 1:3))
    condition!(m, 1 + Lie(V) >= 0; parametric = x[1])
    ir = compile_ir(m; passes = [])
    @test [k.proof for k in ir.options[:top_kernel].kernels] == [:conservative, :odd, :conservative]
    @test length(only(ir.functions).coords) == 5

    for kind in (:even, :bounded, :ideal, :slope, :competing, :margin)
        m = AuxModel()
        x = only(state!(m, PolyDynamics(y -> [y[1]^2], 1)))
        V = auxfunction!(m, :V, Poly(x; deg = kind == :even ? [1] : [2]))
        on = kind == :bounded ? Ball([x], 1) : kind == :ideal ? BasicSet(; eqs = [x^2 - 1]) : FreeSet()
        expr = kind == :competing ? 1 + x^4 + Lie(V) : 1 + Lie(V)
        condition!(m, expr >= 0; on, parametric = kind == :slope ? Lie(V) : nothing, parameter = -1)
        kind == :margin && gram_margin!(m)
        ir = compile_ir(m; passes = [])
        @test ir.options[:top_kernel].status == :skipped
        @test length(only(ir.functions).coords) == 1
    end

    # The constant coefficient of Lie(V) is invertible over Q but can
    # vanish modulo the prime. A non-singleton core must keep the original
    # ansatz if it cannot verify the lifted kernel.
    L = AF.sparse([1, 1], [2, 3], [1//BigInt(AF.MODP), 1//big(1)], 1, 3)
    @test AF._top_sparse_kernel(L) === nothing
end

@testset "leading-degree pre-build reduction" begin
    for cyclic in (false, true), n in (9, 12)
        m = top_ring(n; cyclic)
        ir = compile_ir(m; passes = [])
        full = compile_ir(m; top_kernel = false, passes = [])
        @test length(ir.functions[1].coords) == (cyclic ? 2 : n + 1)
        @test length(ir.dec) < length(full.dec)
        @test ir.options[:top_kernel].status == :certified
        @test only(ir.options[:top_kernel].kernels).nullity == 1
        energy = AF.element_poly(ir.functions[1].table, cyclic ? 2 : n + 1)
        @test length(energy) == n
        @test all(isone, values(energy.terms))
    end
end
