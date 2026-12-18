# Head/tail certificates for the odd KS Galerkin system (review 28, §B1/§B10).
#
# V = a E + Σ_j w_j b_j, E = ½|b|², R = U − E − L_f V ≥ 0 proves  limsup mean E ≤ U.
# R is a quadratic form on x = (1, b):  diagonal + finite Hankel corner + difference band.
# A split K turns positivity for EVERY truncation N ≥ J (and the PDE form limit) into
#   (head)  H_K − diag(β) ⪰ 0                  (one (K+1)×(K+1) rational LDL)
#   (tail)  d_i ≥ s for i > K                  (d monotone, s = Σ j|w_j|/2)
#   (budget) β_i ≥ Σ |omitted entries of row i| for K−J < i ≤ K.
# Nothing of size N is ever built.
module KSHeadTail

using LinearAlgebra, Printf
import JuMP
const MOI = JuMP.MOI

export KSQuadCert, residual_matrix, verify_uniform, replay_B10, b10_certificate, search_quadratic,
    exact_min_U, rationalize_cert, solve_lmi_dual, banded_float_check

const Q = Rational{BigInt}

"λ_k = k² − νk⁴ (linear growth rate of mode k)."
λ(k::Integer, ν::AbstractFloat) = Float64(k)^2 - ν * Float64(k)^4      # no Int overflow at k ≳ 5·10⁴
λ(k::Integer, ν) = big(k)^2 - ν * big(k)^4
λ(k, ν) = k^2 - ν * k^4

"""
    KSQuadCert(ν, a, w, U, K, budget)

w :: Dict{Int,Q} mode ⇒ coefficient (J = max key). budget :: Dict{Int,Q} row ⇒ diagonal amount moved
from the head to pay for omitted off-diagonal entries (rows K−J+1..K).
"""
struct KSQuadCert
    ν::Q
    a::Q
    w::Dict{Int,Q}
    U::Q
    K::Int
    budget::Dict{Int,Q}
end
bandwidth(w) = isempty(w) ? 0 : maximum(keys(w))

"""
    residual_matrix(N, a, w, U, ν; T) -> (N+1)×(N+1) symmetric matrix G with R(b) = [1;b]ᵀ G [1;b]
(review §B1 formula; index 1 ↔ constant, index k+1 ↔ b_k). Modes j > N in w are ignored only if
w_j = 0; otherwise an error (the formula needs j ≤ N).
"""
function residual_matrix(N, a, w, U, ν; T = Q)
    G = zeros(T, N + 1, N + 1)
    G[1, 1] = U
    for k in 1:N
        G[k+1, k+1] = -a * λ(k, ν) - T(1) / 2
    end
    for (j, c) in w
        iszero(c) && continue
        j <= N || error("background mode $j > N")
        G[1, j+1] += -c * λ(j, ν) / 2
        G[j+1, 1] += -c * λ(j, ν) / 2
        for p in 1:j-1                       # Hankel: + (j c/4) Σ_{p+q=j} b_p b_q (ordered pairs)
            G[p+1, j-p+1] += j * c / 4
        end
        for q in 1:N-j                       # band: − (j c/4)·2 Σ_q b_q b_{q+j}
            G[q+1, q+j+1] -= j * c / 4
            G[q+j+1, q+1] -= j * c / 4
        end
    end
    return G
end

"Quadratic form of G as a Dict monomial(sorted Vector{Int}) ⇒ coefficient (for coefficient comparison)."
function form_to_poly(G)
    n = size(G, 1) - 1
    d = Dict{Vector{Int},eltype(G)}()
    add!(m, c) = iszero(c) || (d[m] = get(d, m, zero(c)) + c)
    add!(Int[], G[1, 1])
    for i in 1:n
        add!([i], 2G[1, i+1])
        add!([i, i], G[i+1, i+1])
        for j in i+1:n
            add!([i, j], 2G[i+1, j+1])
        end
    end
    filter!(p -> !iszero(p.second), d)
end

"Exact LDLᵀ (no pivoting) of a rational symmetric matrix; returns the pivots (all must be > 0 for PD)."
function ldl_pivots(A::AbstractMatrix{Q})
    M = copy(A)
    n = size(M, 1)
    piv = Vector{Q}(undef, n)
    for k in 1:n
        p = M[k, k]
        piv[k] = p
        p > 0 || return piv[1:k]
        for i in k+1:n
            iszero(M[i, k]) && continue
            f = M[i, k] / p
            for j in k+1:n
                iszero(M[k, j]) || (M[i, j] -= f * M[k, j])
            end
        end
    end
    return piv
end

"""
    omitted_rowsums(w, K) -> Dict row ⇒ Σ |entries in that row with column > K| (rows ≤ K), and s
s = Σ_j j|w_j|/2 bounds the omitted absolute row sum of every row i > K.
"""
function omitted_rowsums(w, K)
    r = Dict{Int,Q}()
    for (j, c) in w, i in max(1, K - j + 1):K
        r[i] = get(r, i, Q(0)) + j * abs(c) / 4
    end
    s = sum((j * abs(c) / 2 for (j, c) in w); init = Q(0))
    return r, s
end

"""
    verify_uniform(c::KSQuadCert) -> NamedTuple (ok, min_pivot, s, tail_margin, ...)

Exact proof that R ⪰ 0 on every finitely supported b (hence every odd truncation N ≥ J and, via the
form limit, smooth odd PDE solutions). Checks, all in rational arithmetic:
 1. a > 0 and 4ν(K+1)² ≥ 3 (so d_i = −aλ_i − ½ is increasing for i ≥ K+1);
 2. budget_i ≥ omitted row sum of row i for every head row with omitted entries;
 3. d_{K+1} ≥ s (every tail row is diagonally dominant on its omitted entries);
 4. H_K − diag(budget) has strictly positive LDL pivots.
Argument: for the off-head entries use 2|c b_i b_j| ≤ |c|(b_i² + b_j²); each row i absorbs at most its
omitted row sum, which the moved budget (i ≤ K) or the diagonal surplus d_i − s (i > K) pays for.
"""
function verify_uniform(c::KSQuadCert)
    J = bandwidth(c.w)
    K = c.K
    K >= J || return (ok = false, why = "K < J")
    c.a > 0 || return (ok = false, why = "a ≤ 0")
    4 * c.ν * (K + 1)^2 >= 3 || return (ok = false, why = "monotonicity of d not established at K+1")
    r, s = omitted_rowsums(c.w, K)
    for (i, v) in r
        get(c.budget, i, Q(0)) >= v || return (ok = false, why = "budget short in row $i")
    end
    all(1 <= i <= K && v >= 0 for (i, v) in c.budget) || return (ok = false, why = "bad budget rows")
    dK1 = -c.a * λ(K + 1, c.ν) - Q(1) / 2
    dK1 >= s || return (ok = false, why = "tail diagonal d_{K+1} < s")
    H = residual_matrix(K, c.a, c.w, c.U, c.ν)
    for (i, v) in c.budget
        H[i+1, i+1] -= v
    end
    piv = ldl_pivots(H)
    ok = length(piv) == K + 1 && all(>(0), piv)
    return (ok = ok, why = ok ? "" : "head LDL pivot ≤ 0 at $(length(piv))", min_pivot = minimum(piv), s = s,
        tail_margin = dK1 - s, J = J, K = K, U = c.U)
end

"The review's B10 certificate (ν = 4/49, J = 24, K = 48, budget 500 on rows 25..48)."
function b10_certificate()
    D = big(10)^10
    v = [3048631079, 28788373996, 15655671266, 9787355842, 1969598242, 315322553, 59056252, 11232510,
        2167853, 402299, 70330, 11915, 1978]
    a = Q(v[1], D)
    w = Dict(2t => Q(v[t+1], D) for t in 1:12)
    KSQuadCert(Q(4, 49), a, w, Q(11029177, 100000), 48, Dict(i => Q(500) for i in 25:48))
end

"""
    replay_B10(; U) — the review's exact argument as stated (fixed budget 500 ≥ s on rows J+1..K and
d_{K+1} > 500 + s), independent of `verify_uniform`'s per-row budget logic.
"""
function replay_B10(; U = Q(11029177, 100000))
    c = b10_certificate()
    J, K = 24, 48
    s = sum(j * abs(x) / 2 for (j, x) in c.w)
    d(i) = -c.a * λ(i, c.ν) - Q(1) / 2
    conds = (s_lt_10 = s < 10, budget_covers = Q(500) >= s, d49 = d(49) > 500 + s, a_pos = c.a > 0,
        monotone = 4 * c.ν * 49^2 >= 3)
    H = residual_matrix(K, c.a, c.w, U, c.ν)
    for i in J+1:K
        H[i+1, i+1] -= 500
    end
    piv = ldl_pivots(H)
    pd = length(piv) == K + 1 && all(>(0), piv)
    return (ok = pd && all(values(conds)), conds..., head_pd = pd, min_pivot = minimum(piv), s = s)
end

# ---------------------------------------------------------------------------------------------
# Exact optimal U for fixed (a, w, K, budget): R ⪰ 0 ⇔ M ≻ 0 and U ≥ gᵀ M⁻¹ g (Schur on the constant).
function exact_min_U(ν, a, w, K, budget)
    H = residual_matrix(K, a, w, Q(0), ν)
    for (i, v) in budget
        H[i+1, i+1] -= v
    end
    M = H[2:end, 2:end]
    g = H[2:end, 1]
    piv = ldl_pivots(M)
    (length(piv) == K && all(>(0), piv)) || return nothing
    # solve M x = g exactly (Gaussian elimination on rationals)
    x = Matrix{Q}(M) \ Vector{Q}(g)
    return dot(g, x)
end

"Round a Float64 to a rational with denominator `den`."
ratround(x, den) = Q(round(BigInt, BigFloat(x) * den), den)

"""
    rationalize_cert(ν, a, w, K; den, Udigits) -> KSQuadCert with exact budgets (= omitted row sums),
U = exact minimum rounded UP to `Udigits` decimals.
"""
function rationalize_cert(ν, a::Real, w::Dict, K; den = big(10)^10, Udigits = 5)
    aq = ratround(a, den)
    wq = Dict(j => ratround(c, den) for (j, c) in w if round(BigInt, BigFloat(c) * den) != 0)
    r, _ = omitted_rowsums(wq, K)
    Umin = exact_min_U(Q(ν), aq, wq, K, r)
    Umin === nothing && return nothing
    sc = big(10)^Udigits
    U = Q(cld(numerator(Umin) * sc, denominator(Umin)), sc)
    U == Umin && (U += Q(1, sc))   # strict
    return KSQuadCert(Q(ν), aq, wq, U, K, r), Umin
end

# ---------------------------------------------------------------------------------------------
"""
    solve_lmi_dual(c, A0, As, g0, Gs; optimizer) -> (θ, obj, status)

Generic small-parameter orientation for  min cᵀθ  s.t.  A0 + Σ θ_i A_i ⪰ 0,  g0 + Gθ ≥ 0
(A's symmetric n×n, θ ∈ ℝᵖ). We hand MOSEK the conic dual
    max −⟨A0,Y⟩ − g0ᵀy  s.t. ⟨A_i,Y⟩ + (Gᵀy)_i = c_i,  Y ⪰ 0, y ≥ 0
which has p equality rows (not n(n+1)/2), and read θ back from the equality multipliers.
"""
function solve_lmi_dual(c::Vector{Float64}, A0::Matrix{Float64}, As::Vector{Matrix{Float64}},
                        g0::Vector{Float64}, G::Matrix{Float64}; optimizer, silent = true)
    n = size(A0, 1)
    p = length(c)
    m = JuMP.Model(optimizer)
    silent && JuMP.set_silent(m)
    JuMP.@variable(m, Y[1:n, 1:n], PSD)
    JuMP.@variable(m, y[1:length(g0)] >= 0)
    cons = Vector{JuMP.ConstraintRef}(undef, p)
    for i in 1:p
        Ai = As[i]
        nz = findall(!iszero, Ai)
        cons[i] = JuMP.@constraint(m, sum(Ai[I] * Y[I[1], I[2]] for I in nz; init = JuMP.AffExpr(0)) +
                                      sum(G[k, i] * y[k] for k in axes(G, 1) if G[k, i] != 0; init = JuMP.AffExpr(0)) == c[i])
    end
    nz0 = findall(!iszero, A0)
    JuMP.@objective(m, Max, -sum(A0[I] * Y[I[1], I[2]] for I in nz0; init = JuMP.AffExpr(0)) - g0' * y)
    JuMP.optimize!(m)
    # dual of equality row i (JuMP sign convention for Max problems) = −θ_i … fix sign by evaluation
    θ = [JuMP.dual(cons[i]) for i in 1:p]
    obj = JuMP.objective_value(m)
    # sign check: primal objective cᵀθ should match the dual objective
    if abs(dot(c, -θ) - obj) < abs(dot(c, θ) - obj)
        θ = -θ
    end
    return θ, obj, JuMP.termination_status(m)
end

"Same problem handed to JuMP as an LMI in θ (bridged: n(n+1)/2 equality rows). For timing comparisons."
function solve_lmi_primal(c, A0, As, g0, G; optimizer, silent = true)
    m = JuMP.Model(optimizer)
    silent && JuMP.set_silent(m)
    p = length(c)
    JuMP.@variable(m, θ[1:p])
    n = size(A0, 1)
    S = [JuMP.AffExpr(A0[i, j]) for i in 1:n, j in 1:n]
    for k in 1:p, I in findall(!iszero, As[k])
        JuMP.add_to_expression!(S[I], As[k][I], θ[k])
    end
    JuMP.@constraint(m, LinearAlgebra.Symmetric(S) in JuMP.PSDCone())
    JuMP.@constraint(m, g0 .+ G * θ .>= 0)
    JuMP.@objective(m, Min, c' * θ)
    JuMP.optimize!(m)
    return JuMP.value.(θ), JuMP.objective_value(m), JuMP.termination_status(m)
end

"""
    search_quadratic(; ν, J, K, modes = :even, optimizer) -> (a, w::Dict, U_float, status, time)

Affine head SDP for V = aE + Σ_{j≤J} w_j b_j with per-row budgets β_i = Σ_{j: i+j>K} j t_j/4,
t_j ≥ |w_j|, tail inequality d_{K+1}(a) ≥ Σ j t_j/2. θ = (U, a, w, t).
"""
function search_quadratic(; ν = 4 // 49, J = 24, K = 48, modes = :even, optimizer, silent = true,
                          finite = false, orientation = :dual, margin = 1e-9)
    νf = Float64(ν)
    js = modes == :even ? collect(2:2:J) : collect(1:J)
    nw = length(js)
    p = 2 + 2nw                     # U, a, w_1.., t_1..
    n = K + 1
    E(i, j) = (M = zeros(n, n); M[i, j] += 1; i == j || (M[j, i] += 1); M)
    A0 = zeros(n, n)
    for k in 1:K
        A0[k+1, k+1] = -0.5 - margin       # strict interior so the rounded θ still verifies
    end
    As = Matrix{Float64}[]
    push!(As, E(1, 1))                                        # U
    push!(As, Matrix(Diagonal([0.0; [-λ(k, νf) for k in 1:K]])))  # a
    for j in js                                               # w_j
        M = zeros(n, n)
        M[1, j+1] = M[j+1, 1] = -λ(j, νf) / 2
        for q in 1:j-1
            M[q+1, j-q+1] += j / 4
        end
        for q in 1:K-j
            M[q+1, q+j+1] -= j / 4
            M[q+j+1, q+1] -= j / 4
        end
        push!(As, M)
    end
    for j in js                                               # t_j: − budget on rows K−j+1..K
        M = zeros(n, n)
        finite || for i in max(1, K - j + 1):K
            M[i+1, i+1] = -j / 4
        end
        push!(As, M)
    end
    # linear: t_j − w_j ≥ 0, t_j + w_j ≥ 0, a ≥ 0, d_{K+1}(a) − Σ j t_j/2 ≥ 0
    rows = Vector{Vector{Float64}}()
    g0 = Float64[]
    for (t, j) in enumerate(js)
        r = zeros(p); r[2+t] = -1; r[2+nw+t] = 1; push!(rows, r); push!(g0, 0)
        r = zeros(p); r[2+t] = 1; r[2+nw+t] = 1; push!(rows, r); push!(g0, 0)
    end
    r = zeros(p); r[2] = 1; push!(rows, r); push!(g0, 0)
    r = zeros(p); r[2] = -λ(K + 1, νf)
    for (t, j) in enumerate(js)
        r[2+nw+t] = -j / 2
    end
    finite || (push!(rows, r); push!(g0, -0.5 - margin))
    G = reduce(vcat, permutedims.(rows))
    c = zeros(p); c[1] = 1
    t0 = time()
    θ, obj, st = orientation == :dual ? solve_lmi_dual(c, A0, As, g0, G; optimizer, silent) :
                 solve_lmi_primal(c, A0, As, g0, G; optimizer, silent)
    el = time() - t0
    return (a = θ[2], w = Dict(j => θ[2+t] for (t, j) in enumerate(js)), U = θ[1], obj = obj, status = st,
        time = el)
end

"""
    banded_float_check(N, cert) -> smallest Cholesky pivot of the finite-N residual matrix (Float64,
banded storage, O(N J²) time, O(N J) memory). A non-rigorous consistency check of the uniform proof.
"""
function banded_float_check(N, c::KSQuadCert)
    J = bandwidth(c.w)
    ν = Float64(c.ν); a = Float64(c.a)
    w = Dict(j => Float64(x) for (j, x) in c.w)
    # order the constant LAST so the matrix is banded (bandwidth J) with a dense last row/col
    # (arrow): do block elimination of the band, then Schur on the constant.
    # Band storage: B[d+1, i] = entry (i, i+d), d = 0..J.
    B = zeros(J + 1, N)
    for k in 1:N
        B[1, k] = -a * λ(k, ν) - 0.5
    end
    g = zeros(N)
    for (j, x) in w
        g[j] += -x * λ(j, ν) / 2
        for p in 1:j-1
            q = j - p
            p < q && (B[q-p+1, p] += j * x / 4)        # (p,q) and (q,p) both get jx/4; store upper once
            p == q && (B[1, p] += j * x / 4)
        end
        for q in 1:N-j
            B[j+1, q] -= j * x / 4
        end
    end
    # banded LDLᵀ in place (rolling): L stored in B
    minpiv = Inf
    for k in 1:N
        p = B[1, k]
        minpiv = min(minpiv, p)
        p > 0 || return (minpiv = p, at = k, Uneeded = NaN)
        for d in 1:min(J, N - k)           # update row k+d
            lkd = B[d+1, k] / p
            for e in d:min(J, N - k)       # entry (k+d, k+e)
                B[e-d+1, k+d] -= lkd * B[e+1, k]
            end
        end
    end
    # Schur on constant: U ≥ gᵀ M⁻¹ g via banded solve with the factor (recompute: forward/back)
    # forward: y = L⁻¹ g, then gᵀM⁻¹g = Σ y_k² / D_k. L_{k+d,k} = B[d+1,k]/B[1,k] (B[1,k] = D_k)
    y = copy(g)
    for k in 1:N, d in 1:min(J, N - k)
        y[k+d] -= (B[d+1, k] / B[1, k]) * y[k]
    end
    Uneeded = sum(y[k]^2 / B[1, k] for k in 1:N)
    return (minpiv = minpiv, at = 0, Uneeded = Uneeded)
end

end # module
