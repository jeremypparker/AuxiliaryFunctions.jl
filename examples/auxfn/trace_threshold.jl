# P8 pilot (review 28 §B8 (d)): k-sum bound by a trace threshold in the ORIGINAL 6-D tangent space,
# no compound fibre. For a fixed constant metric P and G = P^{-1/2} S_P P^{-1/2}, S_P = (AᵀP + PA)/2,
# A = Df(q) (depends on q only), the sum of the k largest eigenvalues of G is ≤ kτ + tr(P⁻¹Y0)
# whenever Y0 ⪰ 0 and Y0 ⪰ S_P − τP; with polynomial τ(q), Y0(q) and
#     U − kτ − tr(P⁻¹Y0) ≥ 0  on {V(q) ≤ E}
# U bounds the sum of the top k Lyapunov exponents (time averages of tr of G on the tracked k-plane).
# Matrix SOS through SumOfSquares (pilot; not yet package API). Run:
#   julia --project=bench examples/auxfn/trace_threshold.jl
include(joinpath(@__DIR__, "..", "problems", "lyapunov_hamiltonian.jl"))
using DynamicPolynomials, SumOfSquares, MosekTools, JuMP, LinearAlgebra, Printf

function trace_threshold_bound(k, c; E = 3, deg = 2, cert = 4, threads = 8)
    P8 = lyapunov_hamiltonian(; k = 1, degx = 0, degz = 0, E)
    @polyvar q[1:3]
    x = [q; 0; 0; 0]
    topoly(t) = sum((Float64(cc) * prod(x[i] for i in mm; init = 1) for (mm, cc) in t); init = 0.0 * q[1])
    A = [topoly(P8.fibre.Df[i][j]) for i in 1:6, j in 1:6]
    Pm = Diagonal([c, c, c, 1.0, 1.0, 1.0])
    S = (A' * Pm + Pm * A) / 2
    Vq = topoly(P8.hamiltonian.V)
    dom = @set E - Vq >= 0
    m = SOSModel(MosekTools.Optimizer)
    set_silent(m); set_attribute(m, "MSK_IPAR_NUM_THREADS", threads)
    mons = monomials(q, 0:deg)
    @variable(m, τ, Poly(mons))
    Yv = Dict{Tuple{Int,Int},Any}()
    for i in 1:6, j in i:6
        Yv[(i, j)] = @variable(m, variable_type = Poly(mons))
    end
    Y = [1.0 * Yv[(min(i, j), max(i, j))] + 0.0 * q[1] for i in 1:6, j in 1:6]
    @variable(m, U)
    @polyvar w[1:6]                  # matrix SOS as w-quadratic forms (SumOfSquares' matrix cone rejects domains)
    form(M) = sum(w[i] * M[i, j] * w[j] for i in 1:6, j in 1:6)
    @constraint(m, form(Y) >= 0, domain = dom, maxdegree = cert + 2)
    @constraint(m, form(Y - S + τ * Matrix(Pm)) >= 0, domain = dom, maxdegree = cert + 2)
    @constraint(m, U - k * τ - sum(Y[i, i] / Pm[i, i] for i in 1:6) >= 0, domain = dom, maxdegree = cert)
    @objective(m, Min, U)
    t = @elapsed optimize!(m)
    return (U = value(U), status = termination_status(m), seconds = t)
end

if abspath(PROGRAM_FILE) == @__FILE__
    for k in (1, 2), c in (4.0, 6.0, 7.0, 8.0, 12.0)
        r = trace_threshold_bound(k, c)
        @printf("k=%d c=%.2f: U = %.5f  %s  %.1f s\n", k, c, r.U, r.status, r.seconds)
    end
end
