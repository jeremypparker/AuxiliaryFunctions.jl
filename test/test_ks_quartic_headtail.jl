# Quartic head/tail certificate for odd KS (research/ks_headtail/QuarticHeadTail.jl, review 28 §B2).
using Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "examples", "problems", "ks_galerkin.jl"))
include(joinpath(@__DIR__, "..", "research", "ks_headtail", "QuarticHeadTail.jl"))
using .QuarticHeadTail
const QH = QuarticHeadTail
const RQ = Rational{BigInt}

"Lifted poly (z, E, h vars) → b-poly at truncation N with E = ½Σ_{q≤N} b_q²."
function unlift(L, p, N)
    Eb = sumsq(1:N; c = RQ(1, 2))
    out = Pair{Vector{Int},Any}[]
    acc = constpoly(RQ(0))
    for (m, c) in p
        term = constpoly(RQ(c))
        for v in m
            mode = v <= L.l ? v : v - 1
            v != QH.vE(L) && mode > N && (term = constpoly(RQ(0)); break)   # zero padding
            term = v == QH.vE(L) ? pmul(term, Eb) : pmul(term, pvar(mode))
        end
        acc = padd(acc, term)
    end
    acc
end
todict(p) = Dict(m => RQ(c) for (m, c) in canon(p) if !iszero(c))

@testset "KS quartic head/tail" begin
    ν = RQ(4, 49)
    l, K = 4, 10
    L = QH.Layout(l, K)
    # rational, deliberately generic parameters
    U, a, c = RQ(97, 3), RQ(5, 7), RQ(2, 11)
    e = [RQ((-1)^j * j, 13 + j) for j in 1:l]
    P = Dict{Vector{Int},Any}(m => RQ(length(m) + sum(m), 17 + 3sum(m)) * (-1)^sum(m) for m in QH.zmonos(l))
    J = 6                                       # linear background on modes l < j ≤ J
    w = Dict{Int,Any}(j => RQ(3 - j, 5j) for j in l+1:J)
    RK = QH.residual(L, ν, U, a, c, e, P, w)
    for N in (J, K - 1, K, K + 7, 3K)   # zero padding below K, analytic tail above
        Pb = ks_galerkin(; N, ν)
        E = sumsq(1:N; c = RQ(1, 2))
        Vb = padd(pscale(E, a), pscale(pmul(E, E), c), (pscale(pmul(E, pvar(j)), e[j]) for j in 1:l)...,
            canon([m => co for (m, co) in P]), canon([[j] => wj for (j, wj) in w if j <= N]))
        exact = psub(psub(constpoly(U), E), lie(Vb, Pb.dynamics))
        # head part + analytic tail decomposition (the objects the certificate reasons about)
        A = Dict{Vector{Int},Any}(Int[] => a, [QH.vE(L)] => 2c)
        for j in 1:l
            A[[j]] = e[j]
        end
        tail = Dict{Vector{Int},Any}()
        for q in K+1:N
            QH.axpy!(tail, -QH.λ(q, ν), QH.pmul(A, Dict{Vector{Int},Any}([q + 1, q + 1] => RQ(1))))
        end
        for k in 1:J
            γ2 = QH.axpy!(Dict{Vector{Int},Any}(), -RQ(k, 2), QH.dV(L, k, e, P, w))   # coefficient of b_q b_{q+k}
            for q in 1:N-k
                q + k > K || continue
                QH.axpy!(tail, 1, QH.pmul(γ2, Dict{Vector{Int},Any}(sort([QH.vb(L, q), q + k + 1]) => RQ(1))))
            end
        end
        recon = padd(unlift(L, RK, N), unlift(L, tail, N))
        @test todict(recon) == todict(exact)
    end

    @testset "uniform certificate: search + exact verification" begin
        import MosekTools
        r = QH.solve(; l = 6, K = 12, optimizer = MosekTools.Optimizer, Ufix = 39.5)
        @test r.status == QH.MOI.OPTIMAL
        v = QH.verify(r, 4 // 49; Ucert = RQ(79, 2))
        @test v.ok
        # negative control: the same numbers cannot certify a smaller U
        v2 = QH.verify(r, 4 // 49; Ucert = RQ(38))
        @test !v2.ok
        # linear background on modes l < j ≤ J beyond the polynomial head
        r = QH.solve(; l = 6, J = 10, K = 16, optimizer = MosekTools.Optimizer, Ufix = 39.5)
        @test r.status == QH.MOI.OPTIMAL
        @test QH.verify(r, 4 // 49; Ucert = RQ(79, 2)).ok
    end
end
