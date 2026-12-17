# Self-consistency of the problem data in examples/problems.
# Run: julia --project=bench bench/test_problems.jl   (needs only Test + LinearAlgebra)
using Test, LinearAlgebra, Random

const PROBDIR = joinpath(@__DIR__, "..", "examples", "problems")
for f in ("common.jl", "lorenz_mean.jl", "lorenz96.jl", "kolmogorov.jl", "ks_galerkin.jl",
          "barrier_time.jl", "lyapunov_sum.jl", "period_lorenz.jl")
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
        P = lyapunov_sum(system = :lorenz, k = 1, degx = 2, degz = 2)
        @test any(r -> r.kind == :sharp && abs(r.value - 11.8277) < 1e-3, P.reference)
        P = lyapunov_sum(system = :duffing, k = 1, degx = 4, degz = 2)
        @test any(r -> r.kind == :bound && abs(r.value - 0.887897) < 1e-5, P.reference)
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
end
