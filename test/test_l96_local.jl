# Local (window) certificates for Lorenz-96: research/l96_local. Exact bookkeeping tests against the
# problem-format Lie derivative, the explicit-completion baseline, and exact replay of small SDPs.
using Test, Random
include(joinpath(@__DIR__, "..", "research", "l96_local", "ring.jl"))   # loads models.jl, LocalSOS, lorenz96

const RNG = MersenneTwister(20261218)
randq() = LS.Q(rand(RNG, -9:9), rand(RNG, 1:7))
randz(P) = [randq() for _ in 1:LS.nvars(P.M)]
"Generic-value aliasing of a window polynomial onto ring indices (problem format)."
ringpoly(p::LS.Poly, n) = to_ring(p, n)

@testset "l96_local" begin
    @testset "lattice Lie = problem-format Lie on rings (aliasing)" begin
        for n in (5, 16), scaled in (false, true)
            dyn = LS.l96dyn(8; scaled)
            v = LS.Poly(); for m in LS.monomials(-2:2, 1:3); LS.addterm!(v, m, randq()); end
            lhs = to_ring(LS.lie(v, dyn), n)
            rhs = lie(to_ring(v, n), ring_dyn(n; scaled))
            @test iszeropoly(psub(lhs, rhs))
        end
    end

    @testset "defect head: exact residual identity at n = 16 (package Lie)" begin
        n = 16
        for (W, vdeg) in (([0], 1), ([-1, 0, 1], 3), ([-2, -1, 0, 1, 2], 1))
            m = defect_head(n; W, vdeg, scaled = false)
            z = randz(m.P); z[m.a] = abs(z[m.a]) + 1
            U = z[m.Uh] + (n - length(m.I)) * z[m.a] * 64 // 4
            V = padd(sumsq(1:n; c = z[m.a] // 2), to_ring(LS.aeval(m.v, z), n))
            ringR = padd(constpoly(U), [[1, 1] => -1], pscale(lie(V, ring_dyn(n; scaled = false)), -1))
            # the package's own compiled exact Lie kernel agrees with the problem-format one
            @test iszeropoly(psub(lie(V, ring_dyn(n; scaled = false)), pkg_lie(V, ring_dyn(n; scaled = false))))
            head = to_ring(LS.aeval(m.P.cons[1].R, z), n)
            ext = [i for i in 1:n if !(i in [ringsite(k, n) for k in m.I])]
            completion = canon(vcat([[i, i] => z[m.a] for i in ext], [[i] => -8z[m.a] for i in ext],
                                    [Int[] => 16z[m.a] * length(ext)]))   # Σ_ext a(x_i − F/2)²
            @test iszeropoly(psub(ringR, padd(head, completion)))
        end
    end

    @testset "explicit-completion baseline F²(√n+1)²/4 (head SDP, exact replay)" begin
        for n in (16, 32, 128)
            m = defect_head(n; W = [0], vdeg = 0)
            s, r, _ = LS.solve_certified(m.P)
            @test r.ok
            @test Float64(m.scale) * s.opt ≈ completion_baseline(n) rtol = 1e-6
            @test Float64(m.scale * r.obj) ≥ completion_baseline(n) - 1e-6   # certified value is an upper bound
            @test Float64(r.z[m.a]) ≈ 1 + 1 / sqrt(n) rtol = 1e-3
        end
    end

    @testset "bulk + head: exact ring identity at n = 16, 17" begin
        for n in (16, 17)
            m = defect_bulk_head(n; wb = 2, bdeg = 2, H = (-3, 2), Wh = collect(-1:1), hdeg = 1)
            z = randz(m.P)
            V = padd(ring_sum(LS.aeval(m.vb, z), n), to_ring(LS.aeval(m.vh, z), n))
            U = z[m.Uh] + z[m.c] * (n - m.nH)
            ringR = padd(constpoly(U), [[1, 1] => -1], pscale(lie(V, ring_dyn(n)), -1))
            rb = LS.aeval(m.rb, z)
            bulk = canon(reduce(vcat, [to_ring(LS.shiftp(rb, i), n) for i in m.H[2]+1:m.H[1]+n-1 if true]; init = Pair{Vector{Int},Any}[]))
            @test iszeropoly(psub(ringR, padd(bulk, to_ring(LS.aeval(m.Rh, z), n))))
        end
    end

    @testset "sensor model: ring identity with ε = Σy²/2n, μ = Σy/n substituted (n = 16)" begin
        n = 16
        m = defect_sensor(n; wb = 1, bdeg = 2, Wh = [-1, 0, 1], hdeg = 1, gdeg = 2)
        z = randz(m.P)
        ε = sumsq(1:n; c = 1 // (2n)); μ = canon([[i] => 1 // n for i in 1:n])
        function subst(p::LS.Poly)
            out = Pair{Vector{Int},Any}[]
            acc = Pair{Vector{Int},Any}[]
            for (mono, c) in p
                t = [Int[] => c]
                for k in mono
                    t = k == EPS ? pmul(t, ε) : k == MU ? pmul(t, μ) : pmul(t, [[ringsite(k, n)] => 1])
                end
                append!(acc, t)
            end
            canon(acc)
        end
        # V = n g(E/n) + Σ S^i v_b + v_h ; g' given by m.gp (coefficients k g_k): rebuild g
        gp = LS.aeval(m.gp, z)
        G = Pair{Vector{Int},Any}[]
        for (mono, c) in gp       # c·ε^{k−1} = k g_k ε^{k−1}  ⇒  n g_k ε^k
            k = length(mono) + 1
            t = [Int[] => n * c // k]
            for _ in 1:k; t = pmul(t, ε); end
            append!(G, t)
        end
        V = padd(canon(G), ring_sum(LS.aeval(m.vb, z), n), to_ring(LS.aeval(m.vh, z), n))
        U = z[m.Uh] + z[m.c] * (n - m.nH)
        ringR = padd(constpoly(U), [[1, 1] => -1], pscale(lie(V, ring_dyn(n)), -1))
        rb = LS.aeval(m.rb, z)
        bulk = reduce(padd, [subst(LS.shiftp(rb, i)) for i in m.H[2]+1:m.H[1]+n-1])
        @test iszeropoly(psub(ringR, padd(bulk, subst(LS.aeval(m.Rh, z)))))
    end

    @testset "flux certificate: identity on rings and exact replay" begin
        fc = flux_cert(phi_diffsq(); w = 2, vdeg = 2)
        z = randz(fc.P)
        for n in (8, 16, 17)
            @test replay_flux_ring(fc, z, n)
        end
        @test replay_flux_points(fc, z, 40; npts = 1) == 0
        # mean energy: the local certificate reproduces the sharp value F²/2 = 32
        fe = flux_cert(phi_energy(); w = 1, vdeg = 2)
        s, r, _ = LS.solve_certified(fe.P)
        @test r.ok
        @test Float64(fe.scale * r.obj) ≈ 32 rtol = 1e-5
        @test replay_flux_ring(fe, r.z, 16)
    end
end
