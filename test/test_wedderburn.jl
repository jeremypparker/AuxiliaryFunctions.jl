# Unit tests: isotypic_blocks (general Wedderburn decomposition of a Gram basis under a
# finite signed-permutation group). Pure linear algebra; no solver.
using Test, AuxiliaryFunctions, LinearAlgebra, Random
const AF = AuxiliaryFunctions

const M8 = AF.PackedMono{8}

monos(n, degs) = AF.monomials_of(M8, 1:n, degs)

"Signed permutation matrix of (p, s) on span(basis)."
function pmat(p, s, basis)
    idx = Dict(m => i for (i, m) in enumerate(basis))
    w = AF.GroupWork()
    P = zeros(length(basis), length(basis))
    for (j, m) in enumerate(basis)
        sg, m2 = AF.act_ps(p, s, m, w)
        P[idx[m2], j] = sg
    end
    return P
end

copycols(b::AF.IsoBlock, i) = b.U[:, (i-1)*b.m+1:i*b.m]
fac(b) = b.hermitian ? 2 : 1
"Quaternionic blocks: conj(U) lies in span(U) (complex-type blocks have conj(U) ⊥ U)."
isquat(b) = AF.isquaternionic(b)

function realdim(b)
    b.hermitian || return b.m * b.d
    return isquat(b) ? b.m * b.d : 2 * b.m * b.d
end

Qof(blocks, Hs, N) = sum((fac(b) * real(copycols(b, i) * H * copycols(b, i)')
                          for (b, H) in zip(blocks, Hs) for i in 1:b.d); init = zeros(N, N))

function check_decomposition(G, basis; label = "")
    N = length(basis)
    t = @elapsed blocks = AF.isotypic_blocks(G, basis)
    Ps = [pmat(p, s, basis) for (p, s) in AF.elements(G)]
    Pgens = [pmat(AF._pad(g, G.nvars)..., basis) for g in G.gens]
    rng = MersenneTwister(7)
    @testset "$label (|G| = $(length(Ps)), N = $N, $(length(blocks)) blocks, $(round(t; digits = 2)) s)" begin
        # (a) size accounting (real dimensions)
        @test sum(realdim, blocks; init = 0) == N
        for b in blocks
            @test size(b.U) == (N, b.m * b.d)
            # orthonormal columns; real when not hermitian
            @test norm(b.U' * b.U - I) < 1e-9
            b.hermitian || @test norm(imag(b.U)) == 0
        end
        # all blocks together: mutually orthogonal (complex-type conj partners excluded)
        Uall = reduce(hcat, [b.U for b in blocks])
        @test norm(Uall' * Uall - I) < 1e-9
        # (b) alignment: Uᴴ P_g U = ρ(g) ⊗ I_m for every element
        for b in blocks, P in Ps
            X = b.U' * P * b.U
            ρ = X[1:b.m:end, 1:b.m:end]
            @test norm(X - kron(ρ, Matrix(I, b.m, b.m))) < 1e-9
            @test norm(ρ' * ρ - I) < 1e-9
        end
        # random PSD H_b's give an invariant PSD real Q
        Hs = map(blocks) do b
            R = b.hermitian ? randn(rng, ComplexF64, b.m, b.m) : randn(rng, b.m, b.m)
            R * R'
        end
        Q = Qof(blocks, Hs, N)
        @test norm(Q - Q') < 1e-9 * max(1, norm(Q))
        @test eigmin(Symmetric((Q + Q') / 2)) > -1e-9
        for P in Pgens
            @test norm(P' * Q * P - Q) < 1e-9 * max(1, norm(Q))
        end
        # (c) completeness: a random invariant PSD Q is reproduced by PSD blocks
        R = randn(rng, N, N ÷ 2 + 1)
        Q0 = sum(P * (R * R') * P' for P in Ps) / length(Ps)
        Hfit = [AF.gram_projection(b, Q0) for b in blocks]
        @test norm(Qof(blocks, Hfit, N) - Q0) < 1e-9 * norm(Q0)
        for H in Hfit
            @test eigmin(Hermitian((H + H') / 2)) > -1e-9 * norm(Q0)
        end
    end
    return blocks
end

shape(blocks) = sort([(b.m, b.d, b.hermitian) for b in blocks])

cyc(n) = SignedPerm([mod1(i + 1, n) for i in 1:n], ones(Int, n))
refl(n) = SignedPerm([mod1(2 - i, n) for i in 1:n], ones(Int, n))

@testset "isotypic_blocks" begin
    @testset "D5 on 5 variables" begin
        G = AF.SymGroup([cyc(5), refl(5)])
        @test AF.order(G) == 10
        b1 = check_decomposition(G, monos(5, 1:1); label = "D5 degree 1")
        @test shape(b1) == [(1, 1, false), (1, 2, false), (1, 2, false)]
        b2 = check_decomposition(G, monos(5, 0:2); label = "D5 degree ≤ 2")
        @test shape(b2) == [(4, 2, false), (4, 2, false), (5, 1, false)]
        b3 = check_decomposition(G, monos(5, 3:3); label = "D5 degree 3")
        @test shape(b3) == [(2, 1, false), (5, 1, false), (7, 2, false), (7, 2, false)]
    end

    @testset "signed non-abelian (4-cycle with a sign flip + reflection)" begin
        g1 = SignedPerm([2, 3, 4, 1], [1, 1, 1, -1])
        g2 = SignedPerm([4, 3, 2, 1], [1, 1, 1, 1])
        G = AF.SymGroup([g1, g2])
        @test AF.order(G) > 8
        check_decomposition(G, monos(4, 0:2); label = "signed D-type degree ≤ 2")
        check_decomposition(G, monos(4, 3:3); label = "signed D-type degree 3")
        check_decomposition(G, monos(4, 0:4); label = "signed D-type degree ≤ 4")
    end

    @testset "complex-type irreps (cyclic groups)" begin
        b = check_decomposition(AF.SymGroup([cyc(3)]), monos(3, 0:3); label = "Z3 degree ≤ 3")
        @test all(x -> x.d == 1, b)
        @test count(x -> x.hermitian, b) == 1
        b = check_decomposition(AF.SymGroup([cyc(5)]), monos(5, 0:3); label = "Z5 degree ≤ 3")
        @test all(x -> x.d == 1, b)
        @test count(x -> x.hermitian, b) == 2
        b1 = check_decomposition(AF.SymGroup([cyc(5)]), monos(5, 1:1); label = "Z5 degree 1")
        @test shape(b1) == [(1, 1, false), (1, 1, true), (1, 1, true)]
    end

    @testset "Q8 (quaternionic)" begin
        Li = SignedPerm([2, 1, 4, 3], [-1, 1, -1, 1])
        Lj = SignedPerm([3, 4, 1, 2], [-1, 1, 1, -1])
        G = AF.SymGroup([Li, Lj])
        @test AF.order(G) == 8
        b1 = check_decomposition(G, monos(4, 1:1); label = "Q8 degree 1")
        @test shape(b1) == [(2, 2, true)]
        @test isquat(only(b1))
        check_decomposition(G, monos(4, 0:3); label = "Q8 degree ≤ 3")
    end

    @testset "Kolmogorov-like (quarter rotation T, conjugation C)" begin
        # pairs (x_k, y_k) = vars (2k-1, 2k); T rotates pair k by k quarter turns
        T = SignedPerm([2, 1, 3, 4, 6, 5], [-1, 1, -1, -1, 1, -1])
        C = SignedPerm(1:6, [1, -1, 1, -1, 1, -1])
        G = AF.SymGroup([T, C])
        @test AF.order(G) == 8
        check_decomposition(G, monos(6, 0:2); label = "⟨T, C⟩ degree ≤ 2")
        check_decomposition(G, monos(6, 3:3); label = "⟨T, C⟩ degree 3")
        b = check_decomposition(AF.SymGroup([T]), monos(6, 0:3); label = "⟨T⟩ degree ≤ 3")
        @test any(x -> x.hermitian, b)
        @test all(x -> x.d == 1, b)
    end

    @testset "larger groups" begin
        # hyperoctahedral B4 (order 384) and S4 × Z2-sign on 4 variables
        s = SignedPerm([2, 1, 3, 4], [1, 1, 1, 1])
        c = SignedPerm([2, 3, 4, 1], [1, 1, 1, 1])
        f = SignedPerm(1:4, [-1, 1, 1, 1])
        G = AF.SymGroup([s, c, f])
        @test AF.order(G) == 384
        check_decomposition(G, monos(4, 0:4); label = "B4 degree ≤ 4")
        G = AF.SymGroup([s, c])
        check_decomposition(G, monos(4, 0:3); label = "S4 degree ≤ 3")
    end

    @testset "errors" begin
        G = AF.SymGroup([cyc(3)])
        @test_throws ArgumentError AF.isotypic_blocks(G, [AF.mono(M8, 1)])   # not closed
        @test isempty(AF.isotypic_blocks(G, M8[]))
    end
end
