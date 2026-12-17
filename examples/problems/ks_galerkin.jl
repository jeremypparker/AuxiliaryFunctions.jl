# P4: Kuramoto–Sivashinsky, odd (antisymmetric) Fourier–Galerkin truncation.
include(joinpath(@__DIR__, "common.jl"))

"""
    ks_galerkin(; N = 8, degree = 2, ν = 4//49)

u_t = −u u_x − u_xx − ν u_xxxx on x ∈ [0, 2π) periodic, odd solutions
u = Σ_{k=1}^N b_k sin(kx). Galerkin ODE (exact):

    ḃ_k = (k² − νk⁴) b_k − (k/4)[ Σ_{p+q=k} b_p b_q − 2 Σ_{q=1}^{N−k} b_q b_{q+k} ].

ν = (2π/L)² for the standard form u_t + uu_x + u_xx + u_xxxx = 0 on [0, L):
ν = 4/49 ⇔ L = 7π ≈ 21.99 (the classic L = 22). Standard variables are
u_std = √ν·u, t_std = t/ν, so standard mean energy = ν × ours.

Φ = (1/2π)∫u² dx = ½ Σ b_k² ; upper bound on its mean.
"""
function ks_galerkin(; N = 8, degree = 2, ν = 4 // 49)
    N >= 2 || error("N ≥ 2")
    L = [(k, k, k^2 - ν * k^4) for k in 1:N]
    B = Tuple{Int,Int,Int,Rational{Int}}[]
    for k in 1:N
        for p in 1:k-1                     # ordered pairs p + q = k
            q = k - p
            push!(B, (k, min(p, q), max(p, q), -k // 4))
        end
        for q in 1:N-k                     # ordered pairs p − q = ±k, counted twice
            push!(B, (k, q, q + k, 2k // 4))
        end
    end
    dyn = canon_quadratic((form = :quadratic, n = N, c = zeros(Rational{Int}, N), L = L, B = B))
    Φ = sumsq(1:N; c = 1 // 2)
    kmax = floor(Int, sqrt(1 / ν))
    make_problem(; name = "ks_galerkin", kind = :time_average, params = (; N, degree, ν), n = N,
        varnames = ["b$k" for k in 1:N], dynamics = dyn, observable = Φ, direction = :upper,
        sets = (Ω = (ineq = [], eq = []),), degree,
        conserved = [(name = "Σb²", poly = sumsq(1:N), by = :quadratic)],
        symmetries = [(name = "x-shift by π: b_k → (−1)^k b_k", perm = collect(1:N), sign = [(-1)^k for k in 1:N])],
        reference = (ν == 4 // 49 && N >= 8) ? [(value = 10.7628, kind = :estimate,
            source = "IF-RK4 DNS of this truncation (N=8,16,32 agree to 1e-5): attracting state from small random data; bounds must be ≥")] : [],
        notes = "ν=$ν, L=2π/√ν. Linearly unstable modes k ≤ $kmax. Odd subspace removes translations; the remaining " *
                "discrete symmetry b_k → (−1)^k b_k (shift by half a period) is listed. Quadratic V = background method. " *
                "No literature value is pinned for this exact normalisation; see Goluskin & Fantuzzi, Nonlinearity 32 (2019) " *
                "for SDP mean-energy bounds of odd KS solutions vs L.")
end
