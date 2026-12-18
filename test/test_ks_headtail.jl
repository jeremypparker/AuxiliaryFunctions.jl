# Head/tail KS certificates (research/ks_headtail, review 28 §B1/§B10).
using Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "examples", "problems", "ks_galerkin.jl"))
include(joinpath(@__DIR__, "..", "research", "ks_headtail", "KSHeadTail.jl"))
using .KSHeadTail
const KQ = Rational{BigInt}

"Exact R = U − Φ − L_f V from the problem file's own dynamics (term arithmetic, no formula)."
function exact_residual(N, a, w, U, ν)
    P = ks_galerkin(; N, ν)
    V = padd(sumsq(1:N; c = a // 2), canon([[j] => c for (j, c) in w]))
    R = psub(psub(constpoly(U), P.observable), lie(V, P.dynamics))
    Dict(m => KQ(c) for (m, c) in R)
end

@testset "KS head/tail" begin
    @testset "§B1 banded formula = exact Lie derivative (N=$N)" for N in (24, 32, 64)
        ν = KQ(4, 49)
        # rational test weights, all modes ≤ 24 (odd and even), not special
        w = Dict(j => KQ((-1)^j * (3j + 1), 7 + j^2) for j in 1:24)
        a = KQ(13, 17); U = KQ(101, 3)
        G = KSHeadTail.residual_matrix(N, a, w, U, ν)
        lhs = KSHeadTail.form_to_poly(G)
        rhs = exact_residual(N, a, w, U, ν)
        @test keys(lhs) == keys(rhs)
        @test all(lhs[k] == rhs[k] for k in keys(rhs))
        # and the B10 coefficients themselves
        c = KSHeadTail.b10_certificate()
        @test KSHeadTail.form_to_poly(KSHeadTail.residual_matrix(N, c.a, c.w, c.U, c.ν)) ==
              exact_residual(N, c.a, c.w, c.U, c.ν)
    end

    @testset "B10 exterior argument replayed exactly" begin
        r = KSHeadTail.replay_B10()
        @test r.ok
        @test r.s < 10 && r.d49 && r.budget_covers
        @test KSHeadTail.verify_uniform(KSHeadTail.b10_certificate()).ok
        # negative control from the review: U = 110.29176 fails with the same coefficients
        @test !KSHeadTail.replay_B10(; U = KQ(11029176, 100000)).ok
        # a corrupted certificate must fail: shrink the budget below the omitted row sums
        c = KSHeadTail.b10_certificate()
        bad = KSHeadTail.KSQuadCert(c.ν, c.a, c.w, c.U, c.K, Dict(i => KQ(1, 100) for i in 25:48))
        @test !KSHeadTail.verify_uniform(bad).ok
    end

    @testset "search (MOSEK, dual orientation) + exact verification" begin
        import MosekTools
        r = KSHeadTail.search_quadratic(; J = 12, K = 24, optimizer = MosekTools.Optimizer)
        @test r.status in (KSHeadTail.MOI.OPTIMAL,)
        out = KSHeadTail.rationalize_cert(4 // 49, r.a, r.w, 24)
        @test out !== nothing
        cert, Umin = out
        v = KSHeadTail.verify_uniform(cert)
        @test v.ok
        @test 110.29 < Float64(cert.U) < 110.5
        # Float banded consistency check at a large N (non-rigorous): PD and Schur U ≤ certified U
        bc = KSHeadTail.banded_float_check(2000, cert)
        @test bc.minpiv > 0 && bc.Uneeded <= Float64(cert.U)
    end
end
