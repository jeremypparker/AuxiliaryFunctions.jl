# Self-consistency of the problem data in examples/problems.
# Run: julia --project=bench bench/test_problems.jl   (needs only Test + LinearAlgebra)
using Test, LinearAlgebra, Random

const PROBDIR = joinpath(@__DIR__, "..", "examples", "problems")
for f in ("common.jl", "lorenz_mean.jl", "lorenz96.jl", "kolmogorov.jl", "ks_galerkin.jl",
          "barrier_time.jl", "lyapunov_sum.jl", "period_lorenz.jl", "lyapunov_hamiltonian.jl", "lorenz_chain.jl")
    include(joinpath(PROBDIR, f))
end

const FIELDS = (:format, :name, :kind, :params, :n, :nvars, :varnames, :dynamics, :observable,
                :direction, :sets, :degree, :ansatz, :time, :conserved, :symmetries, :reference, :notes)

function check_common(P)
    for f in FIELDS
        @test haskey(P, f)
    end
    @test P.format == 1
    @test P.kind in (:time_average, :barrier, :lyapunov, :period)
    @test P.direction in (:upper, :lower)
    @test length(P.varnames) == P.nvars
    @test haskey(P.sets, :Ω) || haskey(P.sets, :Ωt)
    d = P.dynamics
    @test d.form in (:quadratic, :terms)
    # quadratic and term forms agree numerically
    if d.form == :quadratic
        x = randn(Xoshiro(1), d.n)
        @test eval_f(d, x) ≈ eval_f(to_terms(d), x)
        @test all(j <= k for (_, j, k, _) in d.B)
    end
    # exact coefficients
    coeffs = d.form == :quadratic ? vcat(d.c, [t[3] for t in d.L], [t[4] for t in d.B]) :
             [c for fi in d.f for (_, c) in fi]
    @test all(c -> c isa Union{Integer,Rational}, coeffs)
    # conserved quantities
    for cq in P.conserved
        dd = cq.by == :quadratic ? quadratic_part(d) : d
        @test iszeropoly(lie(cq.poly, dd))
    end
    # symmetries are exact for dynamics, observable and every set
    for s in P.symmetries
        nd = d.n
        @test is_equivariant(d, s.perm[1:nd], s.sign[1:nd])
        P.observable === nothing || @test is_invariant(P.observable, s.perm, s.sign)
        for S in values(P.sets), g in vcat(S.ineq, S.eq)
            @test is_invariant(g, s.perm, s.sign)
        end
    end
end

@testset "problem data" begin
    @testset "P1 lorenz_mean" begin
        for d in (2, 4), obs in (:z, :x2)
            P = lorenz_mean(degree = d, observable = obs)
            check_common(P)
        end
        P = lorenz_mean()
        @test P.n == 3 && P.direction == :upper
        @test any(r -> r.kind == :sharp && r.value == 27, P.reference)
        @test ref_check(lorenz_mean(ρ = 1), 0) == ""
        @test eval_f(P.dynamics, [1.0, 2.0, 3.0]) ≈ [10.0, 28 - 2 - 3, 2 - 8]
        # reference validity check used by the bench worker
        Pz2 = lorenz_mean(degree = 8, observable = :z2)
        @test startswith(ref_check(Pz2, 8.9e-9), "REF-VIOLATION")
        @test ref_check(Pz2, 729.0000001) == ""
        @test startswith(ref_check(period_lorenz(degree = 4), 1.884), "REF-VIOLATION")
        @test ref_check(period_lorenz(degree = 8), 1.5586) == ""
    end

    @testset "P2 lorenz96" begin
        for n in (8, 16, 64), d in (2, 4)
            P = lorenz96(n = n, degree = d)
            check_common(P)
            @test P.n == n && length(P.symmetries) >= 1
        end
        P = lorenz96(n = 10)
        x = randn(Xoshiro(3), 10)
        direct = [(x[mod1(i + 1, 10)] - x[mod1(i - 2, 10)]) * x[mod1(i - 1, 10)] - x[i] + 8 for i in 1:10]
        @test eval_f(P.dynamics, x) ≈ direct
        @test any(c -> c.by == :quadratic, P.conserved)
        @test startswith(ref_check(P, 31), "REF-VIOLATION")
    end

    @testset "P3 kolmogorov" begin
        for (kx, ky) in ((1, 4), (2, 4), (4, 4))
            P = kolmogorov(kx = kx, ky = ky)
            check_common(P)
            @test P.direction == :lower
            @test length(P.conserved) >= 2   # energy and enstrophy
        end
        P = kolmogorov(kx = 1, ky = 4)
        @test P.n == 26
        @test ref_check(P, P.laminar_dissipation) == ""
        @test startswith(ref_check(P, P.laminar_dissipation + 1//100), "REF-VIOLATION")
    end

    @testset "P4 ks_galerkin" begin
        for N in (4, 8, 16)
            P = ks_galerkin(N = N)
            check_common(P)
        end
        # Galerkin coefficients against collocation of u_t = -u u_x - u_xx - ν u_xxxx
        N = 6; P = ks_galerkin(N = N)
        ν = Float64(P.params.ν)
        b = randn(Xoshiro(7), N)
        M = 64; xs = 2π .* (0:M-1) ./ M
        u = [sum(b[k] * sin(k * x) for k in 1:N) for x in xs]
        ux = [sum(k * b[k] * cos(k * x) for k in 1:N) for x in xs]
        rhs = [-(u[m] * ux[m]) for m in 1:M]
        proj = [2 / M * sum(rhs[m] * sin(k * xs[m]) for m in 1:M) for k in 1:N]
        lin = [(k^2 - ν * k^4) * b[k] for k in 1:N]
        @test eval_f(P.dynamics, b) ≈ proj .+ lin atol = 1e-10
    end

    @testset "P5 barrier_time" begin
        for d in (4, 6)
            P = barrier_time(degree = d)
            check_common(P)
            @test P.time !== nothing && P.time.T > 0
            @test haskey(P.sets, :X0)
        end
        P = barrier_time()
        est = first(r for r in P.reference if r.kind == :estimate)
        @test est.value > 0
        # sampled trajectories from X0 stay inside Ω on [0,T]
        inside = true
        for θ in range(0, 2π; length = 24)
            x0 = P.params.center .+ P.params.r0 .* [cos(θ), sin(θ)]
            @test eval_poly(P.sets.X0.ineq[1], [x0; 0.0]) ≈ 0 atol = 1e-12
            for x in rk4(P.dynamics, x0, Float64(P.time.T), 1e-3)
                inside &= all(g -> eval_poly(g, [x; 0.0]) >= 0, P.sets.Ωx.ineq)
            end
        end
        @test inside
    end

    @testset "P6 lyapunov_sum" begin
        for sys in (:lorenz, :duffing)
            P = lyapunov_sum(system = sys, k = 1, degx = 2, degz = 2)
            check_common(P)
            # Φ_k = zᵀ A z and ż = A z − Φ z; check against finite-difference Jacobian
            nx = length(P.fibre.x_idx); nz = length(P.fibre.z_idx)
            rng = Xoshiro(11)
            x = randn(rng, nx); z = normalize(randn(rng, nz))
            X = [x; z]
            fx(xx) = eval_f(P.dynamics, [xx; z])[1:nx]
            J = hcat([(fx(x .+ 1e-6 .* e) .- fx(x .- 1e-6 .* e)) ./ 2e-6 for e in eachcol(Matrix(I, nx, nx))]...)
            Φ = dot(z, J * z)
            @test eval_poly(P.observable, X) ≈ Φ atol = 1e-6
            @test eval_f(P.dynamics, X)[nx+1:end] ≈ J * z .- Φ .* z atol = 1e-6
            @test iszeropoly(lie(sumsq(P.fibre.z_idx), P.dynamics) |> p -> psub(p, pmul(pscale(P.observable, 2), psub(constpoly(1), sumsq(P.fibre.z_idx)))))
        end
        # additive compound: eigenvalues of A^[2] are pairwise sums λ_i + λ_j
        Pd = lyapunov_sum(system = :duffing, k = 2, degx = 2, degz = 0)
        check_common(Pd)
        @test length(Pd.fibre.z_idx) == 6
        A = randn(Xoshiro(5), 4, 4)
        Apoly = [[canon([Int[] => rationalize(A[i, j]; tol = 1e-12)]) for j in 1:4] for i in 1:4]
        C2, _ = additive_compound(Apoly, 2)
        C2f = [isempty(c) ? 0.0 : Float64(c[1].second) for c in C2]
        λ = eigvals(A)
        sums = [λ[i] + λ[j] for i in 1:4 for j in i+1:4]
        @test sort(eigvals(C2f); by = z -> (real(z), imag(z))) ≈ sort(sums; by = z -> (real(z), imag(z))) atol = 1e-8
        # Compare the references with the ordered eigenvalues of Df at the origin.
        λ0 = sort(eigvals([-10.0 10 0; 28 -1 0; 0 0 -8/3]); rev = true)
        for k in 1:3
            P = lyapunov_sum(system = :lorenz, k = k, degx = 2, degz = 2)
            expected = sum(λ0[1:k])
            kind = k == 2 ? :attained : :sharp
            @test any(r -> r.kind == kind && r.value ≈ expected, P.reference)
            @test ref_check(P, expected) == ""
            @test startswith(ref_check(P, expected - 1e-3), "REF-VIOLATION")
        end
        P = lyapunov_sum(system = :lorenz, k = 2, degx = 2, degz = 2)
        @test ref_check(P, 9.161056786796925) == ""
        # Both values display as 9.1610568 in the summary.
        @test startswith(ref_check(P, 9.161056783; rtol = 0), "REF-VIOLATION")
        P = lyapunov_sum(system = :duffing, k = 1, degx = 4, degz = 2)
        @test any(r -> r.kind == :bound && abs(r.value - 0.887897) < 1e-5, P.reference)
    end

    @testset "P8 lyapunov_hamiltonian" begin
        # exterior-power coordinates: all k×k minors (lexicographic rows) of an n×k matrix
        minors(V, S) = [det(V[s, :]) for s in S]
        for k in (1, 2, 3)
            P = lyapunov_hamiltonian(k = k, degx = 2, degz = 2)
            check_common(P)
            nx = 6; m = binomial(6, k)
            @test P.n == nx + m && P.nvars == nx + m
            @test P.fibre.k == k && P.fibre.x_idx == 1:6 && length(P.fibre.z_idx) == m
            hm = P.hamiltonian
            # H is conserved exactly by the augmented dynamics (H depends on x only)
            @test any(c -> c.name == "H" && c.by == :all, P.conserved)
            @test iszeropoly(lie(hm.H, P.dynamics))
            # base field is J∇H exactly
            f0 = P.fibre.f
            for i in 1:3
                @test iszeropoly(psub(f0[i], pderiv(hm.H, 3 + i)))
                @test iszeropoly(padd(f0[3+i], pderiv(hm.H, i)))
            end
            # energy-surface ideal and the redundant ball are in Ω
            @test any(h -> iszeropoly(psub(h, psub(hm.H, constpoly(hm.E)))), P.sets.Ω.eq)
            rng = Xoshiro(100 + k)
            S = P.fibre.subsets
            for trial in 1:5
                x = randn(rng, nx); z = normalize(randn(rng, m)); X = [x; z]
                Jx = [eval_poly(P.fibre.Df[i][j], x) for i in 1:nx, j in 1:nx]
                # Df is a Hamiltonian matrix: Dfᵀ J + J Df = 0
                Jm = [zeros(3, 3) I; -I zeros(3, 3)]
                @test Jx' * Jm + Jm * Jx ≈ zeros(6, 6) atol = 1e-12
                # A^[k] is the k-th exterior power (additive compound) of Df:
                # d/dε Λ^k(V + εJ V) = A^[k] Λ^k V for random V (central difference, exact up to O(ε²))
                Ak = [eval_poly(P.fibre.A[a, b], x) for a in 1:m, b in 1:m]
                V = randn(rng, nx, k); ε = 1e-5
                dw = (minors(V .+ ε .* (Jx * V), S) .- minors(V .- ε .* (Jx * V), S)) ./ 2ε
                @test dw ≈ Ak * minors(V, S) rtol = 1e-7 atol = 1e-8
                # trace identity and eigenvalues = sums of k eigenvalues of Df
                λ = eigvals(Jx)
                sums = [sum(λ[s]) for s in S]
                # (greedy nearest matching: Hamiltonian spectra have ±λ ties that make sorting unstable)
                rest = collect(sums)
                worst = maximum(eigvals(Ak)) do μ
                    j = argmin(abs.(rest .- μ)); d = abs(rest[j] - μ); deleteat!(rest, j); d
                end
                @test worst < 1e-6
                # augmented fibre dynamics and observable
                Φ = dot(z, Ak * z)
                @test eval_poly(P.observable, X) ≈ Φ atol = 1e-10
                @test eval_f(P.dynamics, X) ≈ [eval_f((form = :terms, n = 6, f = f0), x); Ak * z .- Φ .* z] atol = 1e-10
            end
            # time reversal (q,p,t) → (q,−p,−t) is the only remaining (reversing) symmetry:
            # f(Rx) = −R f(x) on the base, and Φ(Rx, Λ^k R z) = −Φ(x, z) on the augmented system
            for r in P.reversing
                @test all(1:nx) do i
                    iszeropoly(padd(substitute(f0[i], r.perm[1:nx], r.sign[1:nx]), pscale(f0[r.perm[i]], r.sign[i])))
                end
                @test iszeropoly(padd(substitute(P.observable, r.perm, r.sign), P.observable))
            end
            @test length(P.reversing) == 1
            # the only symmetry is the projective z → −z
            @test length(P.symmetries) == 1
        end
        # genericity: no nontrivial signed permutation of q (acting identically on p) preserves H
        P = lyapunov_hamiltonian(k = 1)
        H = P.hamiltonian.H
        nsym = 0
        for π in ([1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]), s in Iterators.product((1, -1), (1, -1), (1, -1))
            perm = [π; π .+ 3]; sg = [collect(s); collect(s)]
            nsym += is_invariant(H, perm, sg)
        end
        @test nsym == 1
        # the ball 2E + c − |x|² ≥ 0 contains the energy surface: |q|² − 2V(q) ≤ c everywhere (sampled)
        c = P.hamiltonian.ball_c
        Vq = P.hamiltonian.V
        rngb = Xoshiro(9)
        worst = maximum(1:200_000) do _
            q = randn(rngb, 3) .* (3 * rand(rngb)); sum(abs2, q) - 2eval_poly(Vq, [q; zeros(3)])
        end
        @test worst <= c
        # the energy surface is compact and a short Benettin run shows the symplectic pairing
        les = hamiltonian_lyapunov_spectrum(P; T = 500.0, dt = 0.005, transient = 10.0)
        @test abs(sum(les.λ)) < 1e-6                                  # trace Df = 0 (volume preserving)
        @test all(abs(les.λ[i] + les.λ[7-i]) < 0.03 for i in 1:3)     # symplectic pairing (finite T)
        @test abs(les.λ[3]) < 0.03 && les.λ[1] > 0.05                 # zero pair; chaotic
        @test les.energy_drift < 1e-5
        @test all(isfinite, P.spectrum.lyapunov_exponents.λ)
        # The validated orbit supplies a floor. The finite-time estimate is diagnostic.
        for k in (1, 2, 3)
            Pk = lyapunov_hamiltonian(k = k)
            floor = only(r.value for r in Pk.reference if r.kind == :attained)
            est = only(r.value for r in Pk.reference if r.kind == :estimate)
            @test 0 < floor < est
            @test ref_check(Pk, floor) == ""
            @test startswith(ref_check(Pk, floor - 1e-3), "REF-VIOLATION")
        end
    end

    @testset "P7 period_lorenz" begin
        for d in (3, 4)
            P = period_lorenz(degree = d)
            check_common(P)
        end
        P = period_lorenz(degree = 8)
        @test abs(P.period_from_C(14626 // 100) - 1.5586) < 1e-3
        @test any(r -> r.kind == :bound, P.reference)
        # The scaled system is Lorenz(10, 28, 8/3) under x = X/25, τ = 3t
        X = [1.3, -0.7, 20.0]
        F(X) = [10 * (X[2] - X[1]), X[1] * (28 - X[3]) - X[2], X[1] * X[2] - 8 / 3 * X[3]]
        @test eval_f(P.dynamics, X ./ 25) ≈ 3 .* F(X) ./ 25
    end

    @testset "P10 lorenz_chain" begin
        for n in (2, 5), d in (2, 4)
            P = lorenz_chain(n = n, degree = d)
            check_common(P)
            @test P.n == 3n && isempty(P.symmetries)
        end
        n = 5
        P = lorenz_chain(n = n)
        u = randn(Xoshiro(5), 3n)
        x(i) = u[3i-2]; y(i) = u[3i-1]; z(i) = u[3i]
        direct = reduce(vcat, [[10 * (y(i) - x(i)) + sum(x(j) - x(i) for j in (i - 1, i + 1) if 1 <= j <= n) + (i == 1),
                                (26 + 2 * mod(i, 3)) * x(i) - y(i) - x(i) * z(i), x(i) * y(i) - 8 / 3 * z(i)] for i in 1:n])
        @test eval_f(P.dynamics, u) ≈ direct
        # no symmetry: neither the Lorenz sign flip nor the chain reflection
        flip = vcat([[-1, -1, 1] for _ in 1:n]...)
        @test !is_equivariant(P.dynamics, collect(1:3n), flip)
        refl = vcat([[3(n + 1 - i) - 2, 3(n + 1 - i) - 1, 3(n + 1 - i)] for i in 1:n]...)
        @test !is_equivariant(P.dynamics, refl, ones(Int, 3n))
    end
end
