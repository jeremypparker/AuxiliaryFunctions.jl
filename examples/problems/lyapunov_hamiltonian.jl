# P8: upper bounds on sums of the leading k = 1, 2, 3 Lyapunov exponents of a GENERIC
# 3-degree-of-freedom polynomial Hamiltonian system on a compact energy surface, via the
# sphere projection of Parker & Goluskin, arXiv:2510.14870 (Prop. 2.6).
#
# Formulation mirrors C:/Users/jparker002/projects/LEs etc/Parker_Goluskin_LEs/hamiltonian_spherical_projection.jl
# (energy ideal H = E with a free multiplier, redundant ball with an SOS multiplier, sphere |z|² = 1 with
# a free multiplier, tangent-degree-graded bases), but the Hamiltonian is NOT the paper's B3-symmetric
# quartic: at the user's request it is a deliberately generic potential with cubic and quartic couplings
# and no reflection or permutation symmetry, so that no symmetry reduction is available.
include(joinpath(@__DIR__, "common.jl"))
@isdefined(additive_compound) || include(joinpath(@__DIR__, "lyapunov_sum.jl"))

# ---------------------------------------------------------------------------------------------
# The Hamiltonian. x = (q1, q2, q3, p1, p2, p3), H = |p|²/2 + V(q),
#   V(q) = ½q1² + (3/5)q2² + (7/10)q3²                          (distinct frequencies: no permutations)
#        + q1²q2² + (3/4)q2²q3² + (5/4)q1²q3²                  (strong generic coupling, as in the paper's system)
#        + (1/20)(q1⁴ + q2⁴ + q3⁴)                              (makes the quartic part positive definite)
#        + (1/5)q1²q2 + (1/4)q1q3² + (1/5)q1q2q3                (cubic: breaks every reflection q_i → −q_i)
# ---------------------------------------------------------------------------------------------
const HAM_V = canon(Pair{Vector{Int},Rational{Int}}[
    [1, 1] => 1 // 2, [2, 2] => 3 // 5, [3, 3] => 7 // 10,
    [1, 1, 2, 2] => 1 // 1, [2, 2, 3, 3] => 3 // 4, [1, 1, 3, 3] => 5 // 4,
    [1, 1, 1, 1] => 1 // 20, [2, 2, 2, 2] => 1 // 20, [3, 3, 3, 3] => 1 // 20,
    [1, 1, 2] => 1 // 5, [1, 3, 3] => 1 // 4, [1, 2, 3] => 1 // 5])
const HAM_H = padd(HAM_V, canon([[4, 4] => 1 // 2, [5, 5] => 1 // 2, [6, 6] => 1 // 2]))
# c ≥ max_q (|q|² − 2V(q)) (numerical global max 9.9e−5, near the origin, by 1000-start gradient ascent; rounded up); then on {H = E}
# |x|² = |q|² + 2(E − V(q)) ≤ 2E + c, so the ball 2E + c − |x|² ≥ 0 is redundant on the energy surface.
const HAM_BALL_C = 1 // 50

"""
    hamiltonian_lyapunov_spectrum(P; x0 = nothing, T = 1e4, dt = 0.01, renorm = 10, seed = 1)

All six Lyapunov exponents of the base Hamiltonian flow of problem `P` by the Benettin/QR method
(RK4 on x and the 6×6 tangent matrix, modified Gram–Schmidt every `renorm` steps). `x0 = nothing`
picks a random point on {H = E}. Returns `(λ, x0, energy_drift, T)`, λ sorted descending.
Dependency-free (no LinearAlgebra), Float64.
"""
function hamiltonian_lyapunov_spectrum(P; x0 = nothing, T = 1e4, dt = 0.01, renorm = 10, seed = 1, transient = 100.0)
    f = P.fibre.f; Df = P.fibre.Df; H = P.hamiltonian.H; E = Float64(P.hamiltonian.E)
    cf = [[(Float64(c), m) for (m, c) in fi] for fi in f]
    cJ = [[(Float64(c), m) for (m, c) in Df[i][j]] for i in 1:6, j in 1:6]
    ev(t, x) = (s = 0.0; for (c, m) in t; v = c; for i in m; v *= x[i]; end; s += v; end; s)
    if x0 === nothing
        # random q with V(q) < E, then p on the sphere |p|² = 2(E − V(q))
        st = UInt64(seed) * 0x9E3779B97F4A7C15
        rnd() = (st = st * 0x5851F42D4C957F2D + 0x14057B7EF767814F; Float64(st >> 11) / 2.0^53)
        nrm() = sqrt(-2log(rnd() + 1e-300)) * cos(2π * rnd())
        local q, Vq
        while true
            q = [0.8 * nrm() for _ in 1:3]
            Vq = ev([(Float64(c), m) for (m, c) in P.hamiltonian.V], [q; 0.0; 0.0; 0.0])
            Vq < E && break
        end
        p = [nrm() for _ in 1:3]; p .*= sqrt(2(E - Vq)) / sqrt(sum(abs2, p))
        x0 = [q; p]
    end
    x = Float64.(x0)
    Y = [Float64(i == j) for i in 1:6, j in 1:6]
    rhs(x, Y) = ([ev(cf[i], x) for i in 1:6], [ev(cJ[i, j], x) for i in 1:6, j in 1:6] * Y)
    function step(x, Y)
        k1x, k1Y = rhs(x, Y)
        k2x, k2Y = rhs(x .+ dt / 2 .* k1x, Y .+ dt / 2 .* k1Y)
        k3x, k3Y = rhs(x .+ dt / 2 .* k2x, Y .+ dt / 2 .* k2Y)
        k4x, k4Y = rhs(x .+ dt .* k3x, Y .+ dt .* k3Y)
        x .+ dt / 6 .* (k1x .+ 2k2x .+ 2k3x .+ k4x), Y .+ dt / 6 .* (k1Y .+ 2k2Y .+ 2k3Y .+ k4Y)
    end
    function mgs!(Y)
        r = zeros(6)
        for j in 1:6
            for i in 1:j-1
                d = sum(Y[:, i] .* Y[:, j]); Y[:, j] .-= d .* Y[:, i]
            end
            r[j] = sqrt(sum(abs2, Y[:, j])); Y[:, j] ./= r[j]
        end
        r
    end
    for _ in 1:round(Int, transient / dt)          # settle onto the attractor's measure (x only)
        x, _ = step(x, zeros(6, 6))
    end
    xs = copy(x)
    sums = zeros(6); nst = round(Int, T / dt)
    for s in 1:nst
        x, Y = step(x, Y)
        if s % renorm == 0 || s == nst
            sums .+= log.(mgs!(Y))
        end
    end
    drift = abs(ev([(Float64(c), m) for (m, c) in H], x) - E)
    (λ = sort(sums ./ (nst * dt); rev = true), x0 = xs, energy_drift = drift, T = nst * dt)
end

"""
    lyapunov_hamiltonian(; k = 1, degx = 2, degz = 2, E = 3)

Augmented system in (x, z), x ∈ ℝ⁶ on the energy surface {H = E}, z ∈ S^{m−1}, m = C(6,k):
ẋ = J∇H(x), ż = A z − Φ z with A = Df^[k] (additive compound, lexicographic k-subsets as in the
repo's `add_comp`) and Φ = zᵀAz. Upper bound B on the mean of Φ (= sum of the top k LEs) via

    B − Φ − f·∇V − ρ₁·(H − E) − ρ₂·(2E + c − |x|²) − ρ₃·(1 − |z|²)  SOS,   ρ₂ SOS

(the repo writes +LV; V ↦ −V). Bases (repo's `make_symmetric_basis`/`filter_basis` with the only
remaining group {z → ±z}, so plain monomials, even in z):
V: x-deg ≤ degx ⊗ z-deg ∈ 0:2:degz; ρ₃ (sphere): x ≤ degx+2, z ≤ degz; ρ₂ (ball, SOS): x ≤ degx,
z ≤ degz+2; ρ₁ (energy): x ≤ degx−2, z ≤ degz+2.
"""
function lyapunov_hamiltonian(; k = 1, degx = 2, degz = 2, E = 3)
    1 <= k <= 5 || error("k must be in 1:5")
    nx = 6
    H = HAM_H; Vq = HAM_V
    # f = J∇H, J = [0 I; −I 0]: q̇ = ∂H/∂p, ṗ = −∂H/∂q
    f = [[pderiv(H, 3 + i) for i in 1:3]; [pscale(pderiv(H, i), -1) for i in 1:3]]
    Df = [[pderiv(f[i], j) for j in 1:nx] for i in 1:nx]
    A, S = additive_compound(Df, k)
    m = length(S)
    zi = collect(nx+1:nx+m)
    Az = [padd([pmul(A[a, b], pvar(zi[b])) for b in 1:m]...) for a in 1:m]
    Φ = padd([pmul(pvar(zi[a]), Az[a]) for a in 1:m]...)
    F = vcat(f, [psub(Az[a], pmul(Φ, pvar(zi[a]))) for a in 1:m])
    dyn = (form = :terms, n = nx + m, f = F)
    xs = collect(1:nx)
    energy = psub(H, constpoly(E))
    R2 = 2E + HAM_BALL_C
    ball = canon([Int[] => R2, [[i, i] => -1 for i in xs]...])
    sphere = canon([Int[] => 1, [[z, z] => -1 for z in zi]...])
    Ω = (ineq = [ball], eq = [energy, sphere])
    box(dx, dz) = dx < 0 ? Vector{Int}[] :
        [vcat(mx, mz) for mx in monomial_list(xs, 0:dx) for mz in monomial_list(zi, 0:2:dz)]
    ansatz = (V = box(degx, degz),
              multipliers = [(constraint = energy, monomials = box(degx - 2, degz + 2), sos = false, name = "rho1 energy"),
                             (constraint = ball, monomials = box(degx, degz + 2), sos = true, name = "rho2 ball"),
                             (constraint = sphere, monomials = box(degx + 2, degz), sos = false, name = "rho3 sphere")],
              sparsity = :sign_symmetry,
              residual = "B − Φ − f·∇V − ρ₁(H−E) − ρ₂(2E+c−|x|²) − ρ₃(1−|z|²) SOS and ρ₂ SOS (repo writes +LV: V ↦ −V); " *
                         "ρ₂ is a polynomial on its listed monomials constrained SOS, as in the repo")
    syms = [(name = "projective z → −z", perm = collect(1:nx+m), sign = [fill(1, nx); fill(-1, m)])]
    # time reversal R = diag(1,1,1,−1,−1,−1) on x; tangent action Λ^k R on z (a signed identity on subsets)
    zsign = [(-1)^count(>(3), s) for s in S]
    reversing = [(name = "time reversal (q, p, t) → (q, −p, −t), z → Λ^k R z: f(Rx) = −R f(x), Φ ↦ −Φ",
                  perm = collect(1:nx+m), sign = [1, 1, 1, -1, -1, -1, zsign...])]
    # --- references: Benettin/QR (`hamiltonian_lyapunov_spectrum`), RK4 dt = 0.005, T = 5·10⁵ after a 10³
    # transient, six random initial conditions on H = 3 (seeds 1:6); see HAM_LES below.
    les = HAM_LES
    ref = Any[]
    if E == 3 && k <= 3
        s = les.sums[k]
        push!(ref, (value = 387 // 5000, kind = :attained,
                    source = "Validated lower endpoint for the axial periodic orbit with one positive exponent and four zeros (axial_orbit_validated.jl)"))
        push!(ref, (value = s.min, kind = :estimate,
                    source = "Finite-time Benettin/QR in the chaotic sea (report 25) from $(les.n_ic) ICs with T = $(les.T), " *
                             "mean $(s.mean) and range [$(s.min), $(s.max)]"))
        haskey(HAM_NAIVE, (k, degx, degz)) && push!(ref, (value = HAM_NAIVE[(k, degx, degz)], kind = :bound,
            source = "naive SumOfSquares→MOSEK baseline (examples/naive/lyapunov_hamiltonian.jl), Float64"))
    end
    notes = "Generic 3-dof Hamiltonian (NOT the paper's B3-symmetric quartic: chosen per user request for a system " *
            "without special symmetries). Energy surface H = E compact (quartic confining). The only exact symmetry is " *
            "the projective z → −z; time reversal is a reversing symmetry (`P.reversing`), which with the symplectic " *
            "structure makes the LE spectrum symmetric: λ_i + λ_{7−i} = 0, Σλ = 0, and λ₃ = λ₄ = 0 (flow direction and " *
            "its symplectic partner) on every ergodic measure without equilibria; hence M₃ = M₂ for the maxima over " *
            "invariant measures and the k = 3 problem must converge to the k = 2 value. f has quadratic terms, so there " *
            "is no x-parity restriction on bases (unlike the paper's system). The ball 2E + c − |x|² is redundant on " *
            "{H = E} with c = $(HAM_BALL_C) ≥ max(|q|² − 2V); in fact 2V − |q|² + c is SOS for c ≥ 9.878e−5 (MOSEK, " *
            "= the numerical global max), so 2E + c − |x|² = 2(E − H) + σ(q) lies in the quadratic module of the energy " *
            "ideal and the ball multiplier can be dropped by a driver that works modulo H − E."
    make_problem(; name = "lyapunov_hamiltonian", kind = :lyapunov, params = (; k, degx, degz, E),
        n = nx + m, varnames = [["q1", "q2", "q3", "p1", "p2", "p3"]; ["z$(join(s))" for s in S]],
        dynamics = dyn, observable = Φ, direction = :upper, sets = (Ω = Ω,),
        degree = degx + degz, ansatz, symmetries = syms, reference = ref, notes,
        conserved = [(name = "H", poly = H, by = :all)],
        fibre = (k = k, x_idx = xs, z_idx = zi, subsets = S, A = A, f = f, Df = Df),
        hamiltonian = (H = H, V = Vq, E = E, dof = 3, q_idx = 1:3, p_idx = 4:6,
                       J = [zeros(Int, 3, 3) [i == j for i in 1:3, j in 1:3]; -[i == j for i in 1:3, j in 1:3] zeros(Int, 3, 3)],
                       ball_c = HAM_BALL_C, ball_R2 = R2),
        reversing = reversing,
        spectrum = (n = 6, pairing = "λ_i + λ_{7−i} = 0", zero_pair = (3, 4), lyapunov_exponents = les))
end

# Benettin/QR reference spectrum at E = 3 (filled in from the long runs; see the report).
# λ = mean over the six ICs (each pair sums to 0 within 4e−6, λ₃ ≈ 2e−5 is the zero pair, energy drift 7e−6).
const HAM_LES = (λ = [0.16637, 0.06770, 0.00002, -0.00002, -0.06770, -0.16637],
                 sums = [(mean = 0.16637, sd = 0.00147, min = 0.16407, max = 0.16807),
                         (mean = 0.23406, sd = 0.00238, min = 0.23051, max = 0.23680),
                         (mean = 0.23409, sd = 0.00238, min = 0.23054, max = 0.23683)],
                 E = 3, T = 5e5, dt = 0.005, n_ic = 6)
# Naive-chain bounds, (k, degx, degz) => bound (filled in from bench/results).
const HAM_NAIVE = Dict{Tuple{Int,Int,Int},Float64}((1, 2, 0) => 3.0874329931359537)
