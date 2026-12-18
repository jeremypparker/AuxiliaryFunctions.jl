# Quartic head/tail certificates for odd KS (review 28 §B2), uniform in the truncation N.
#
# Dictionary:  V = aE + cE² + Σ_{j≤l} e_j E b_j + P(z),   z = (b_1..b_l), P ∈ span{z^α : 1 ≤ |α| ≤ 3}.
# Lift E to an independent variable. Then R = U − E − L_f V is a polynomial in (z, E, h) (h = modes > l)
# of degree ≤ 2 in h, and its h-quadratic part is   diag D_q(z,E) + Toeplitz band (distance k ≤ l)
#     D_q = −λ_q·A(z,E) + μ(z,E),   A = a + 2cE + e·z,   γ_k(z,E) = −(k/4)·∂_{z_k}V   (q > 2l).
# Split at K ≥ 2l:
#   head:   T := R_K + μ(|z|²+|h_K|²−2E) − Σ_{K−l<i≤K} β_i h_i²  =  σ0 + (2E−|z|²)σ1 + (2E−|z|²−|h_K|²)σ2
#           (σ0 over [1,z,z⊗z,E,h,h⊗z], σ1 over [1,z,h], σ2 over [1,z]; all variables up to mode K)
#   budget: β_i = Σ_{k: i+k>K} τ_k,  τ_k ± (k/4)∂_kV ≥ 0 on the domain Ω = {2E ≥ |z|²}
#   tail:   A ≥ 0 on Ω,  D_{K+1} − 2Σ_k τ_k ≥ 0 on Ω   (−λ_q increasing for q ≥ 3 ⇒ all q > K)
# A weighted-degree-2 polynomial p = p0 + p_z·z + zᵀCz + p_E E is ≥ 0 on Ω iff p_E ≥ 0 and
# [p0 p_z/2; p_z/2 C + p_E/2·I] ⪰ 0 (substitute E = |z|²/2 + t, t ≥ 0) — an exact small-matrix test.
# Identity on the variety E = |b|²/2 (any N ≥ l, zero padding):  R(b) = σ0 + … + [tail form] ≥ 0.
module QuarticHeadTail

using LinearAlgebra, Printf
import JuMP
const MOI = JuMP.MOI

const Q = Rational{BigInt}
const Mono = Vector{Int}
const Poly{T} = Dict{Mono,T}

λ(k, ν) = k^2 - ν * k^4

# ------------------------------------------------------------------ polynomial helpers (generic T)
mmul(a::Mono, b::Mono) = sort!(vcat(a, b))
function addto!(p::Dict, m::Mono, c)
    if haskey(p, m)
        p[m] += c
    else
        p[m] = c
    end
    p
end
"p += s * q (s scalar, q numeric or generic)"
function axpy!(p::Dict, s, q::Dict)
    for (m, c) in q
        addto!(p, m, s * c)
    end
    p
end
function pmul(p::Dict, q::Dict)
    out = Dict{Mono,Any}()
    for (m1, c1) in p, (m2, c2) in q
        addto!(out, mmul(m1, m2), c1 * c2)
    end
    out
end
function deriv(p::Dict, i::Int)
    out = Dict{Mono,Any}()
    for (m, c) in p
        k = count(==(i), m)
        k == 0 && continue
        mm = copy(m)
        deleteat!(mm, findfirst(==(i), mm))
        addto!(out, mm, k * c)
    end
    out
end

# ------------------------------------------------------------------ layout
"""
Variables: z_k ↔ k (k = 1..l), E ↔ l+1, b_q ↔ l+1+(q−l) = q+1 for l < q ≤ K. So mode q ↦ vidx(q).
"""
struct Layout
    l::Int
    K::Int
end
vz(L::Layout, k) = k
vE(L::Layout) = L.l + 1
vb(L::Layout, q) = q <= L.l ? q : q + 1          # mode q ⇒ variable index
nvars(L::Layout) = L.K + 1

"z-monomials of degree 1..3 (the P dictionary)."
zmonos(l, degs = 1:3) = [m for d in degs for m in multisets(l, d)]
function multisets(l, d)
    d == 0 && return [Int[]]
    out = Mono[]
    rec(start, cur) = length(cur) == d ? push!(out, copy(cur)) :
        for i in start:l
            push!(cur, i); rec(i, cur); pop!(cur)
        end
    rec(1, Int[])
    out
end
"weighted-degree-2 basis in (z,E): 1, z_i, z_iz_j, E"
w2monos(L::Layout) = vcat([Int[]], [[i] for i in 1:L.l], multisets(L.l, 2), [[vE(L)]])

# ------------------------------------------------------------------ the lifted Galerkin field (numeric)
"""
Head field up to mode K, in lifted variables: f_k for k ≤ l (polys in vars), Λ_K = Σ_{q≤K} λ_q b_q².
B_k(b) = −(k/4)[Σ_{p+q=k} b_p b_q − 2Σ_{q, q+k ≤ K} b_q b_{q+k}].
"""
function head_field(L::Layout, ν, J = L.l)
    K = L.K
    T = typeof(ν)
    f = [Dict{Mono,Any}() for _ in 1:J]
    for k in 1:J
        addto!(f[k], [vb(L, k)], λ(k, ν))
        for p in 1:k-1
            addto!(f[k], mmul([vb(L, p)], [vb(L, k - p)]), T(-k // 4))
        end
        for q in 1:K-k
            addto!(f[k], mmul([vb(L, q)], [vb(L, q + k)]), T(2k // 4))
        end
    end
    Λ = Dict{Mono,Any}(mmul([vb(L, q)], [vb(L, q)]) => λ(q, ν) for q in 1:K)
    return f, Λ
end

"""
    residual(L, ν, U, a, c, e, P) -> Poly in lifted vars:  R_K = U − E − L V  (V in lifted form).
Generic in coefficient type (JuMP AffExpr or Rational).
P :: Dict{Mono(z indices), coeff}.
"""
function residual(L::Layout, ν, U, a, c, e, P, w = Dict{Int,Any}())
    J = max(L.l, maximum(keys(w); init = 0))
    f, Λ = head_field(L, ν, J)
    iE = vE(L)
    V = Dict{Mono,Any}()
    addto!(V, [iE], a)
    addto!(V, [iE, iE], c)
    for j in 1:L.l
        addto!(V, mmul([j], [iE]), e[j])
    end
    for (m, co) in P
        addto!(V, m, co)
    end
    R = Dict{Mono,Any}()
    addto!(R, Int[], U)
    addto!(R, [iE], -1)
    for k in 1:L.l
        axpy!(R, -1, pmul(deriv(V, k), f[k]))
    end
    axpy!(R, -1, pmul(deriv(V, iE), Λ))
    for (j, wj) in w                       # linear background on modes l < j ≤ J
        axpy!(R, -wj, f[j])
    end
    return R
end

"∂_{z_k}V as a weighted-degree-2 polynomial in (z, E)."
function dV(L::Layout, k, e, P, w = Dict{Int,Any}())
    k > L.l && return Dict{Mono,Any}(Int[] => w[k])
    d = deriv(P, k)
    addto!(d, [vE(L)], e[k])
    d
end

"Coefficients of a w2 poly as (p0, pz[l], C[l×l] symmetric, pE)."
function w2parts(L::Layout, p::Dict)
    l = L.l
    p0 = get(p, Int[], 0)
    pz = [get(p, [i], 0) for i in 1:l]
    C = Matrix{Any}(undef, l, l)
    for i in 1:l, j in 1:l
        C[i, j] = i == j ? get(p, [i, i], 0) : get(p, sort([i, j]), 0) / 2
    end
    pE = get(p, [vE(L)], 0)
    for m in keys(p)
        (length(m) <= 2 && (isempty(m) || all(<=(l), m) || m == [vE(L)])) || error("not a w2 poly: $m")
    end
    return p0, pz, C, pE
end
"The exact Ω-positivity matrix of a w2 poly: [p0 pz'/2; pz/2 C + pE/2 I] (with pE ≥ 0 separately)."
function omega_matrix(L::Layout, p::Dict)
    p0, pz, C, pE = w2parts(L, p)
    l = L.l
    M = Matrix{Any}(undef, l + 1, l + 1)
    M[1, 1] = p0
    for i in 1:l
        M[1, i+1] = M[i+1, 1] = pz[i] / 2
        for j in 1:l
            M[i+1, j+1] = C[i, j] + (i == j ? pE / 2 : 0)
        end
    end
    return M, pE
end

# ------------------------------------------------------------------ Gram bases
function sigma0_basis(L::Layout)
    l, K = L.l, L.K
    B = Mono[Int[]]
    append!(B, [[i] for i in 1:l])
    append!(B, multisets(l, 2))
    push!(B, [vE(L)])
    for q in l+1:K
        push!(B, [vb(L, q)])
        for i in 1:l
            push!(B, sort([vb(L, q), i]))
        end
    end
    B
end
sigma1_basis(L::Layout) = vcat([Int[]], [[i] for i in 1:L.l], [[vb(L, q)] for q in L.l+1:L.K])
sigma2_basis(L::Layout) = vcat([Int[]], [[i] for i in 1:L.l])

# ------------------------------------------------------------------ the SDP
"""
    solve(; l, K, ν, finite, optimizer, Ufix) -> NamedTuple of Float values

finite = true: the truncation N = K exactly (no budget, no tail conditions; σ2's localiser ≡ 0 then).
Ufix = nothing minimises U; a number fixes U and maximises the smallest-eigenvalue margin t of σ0
(scaled identity) for a robust interior point before rounding.
"""
function solve(; l, K, J = l, ν = 4 // 49, finite = false, optimizer, Ufix = nothing, silent = true, threads = 8,
               scale_gram = true)
    finite || K >= max(2l, l + J) || error("need K ≥ max(2l, l+J)")
    L = Layout(l, K)
    νf = Float64(ν)
    m = JuMP.Model(optimizer)
    silent && JuMP.set_silent(m)
    try
        JuMP.set_attribute(m, "MSK_IPAR_NUM_THREADS", threads)
    catch
    end
    JuMP.@variable(m, U)
    if Ufix === nothing
        tm_ = 0.0
    else
        JuMP.@variable(m, t)
        tm_ = t
    end
    JuMP.@variable(m, a)
    JuMP.@variable(m, c)
    JuMP.@variable(m, e[1:l])
    zm = zmonos(l)
    JuMP.@variable(m, pc[1:length(zm)])
    P = Dict{Mono,Any}(zm[i] => pc[i] for i in eachindex(zm))
    w2 = w2monos(L)
    JuMP.@variable(m, μc[1:length(w2)])
    μ = Dict{Mono,Any}(w2[i] => μc[i] for i in eachindex(w2))
    JuMP.@variable(m, wv[l+1:J])
    w = Dict{Int,Any}(j => wv[j] for j in l+1:J)
    R = residual(L, νf, U, a, c, e, P, w)
    T = Dict{Mono,Any}(k => v for (k, v) in R)
    # + μ (|z|² + |h_K|² − 2E)
    geq = Dict{Mono,Any}([vb(L, q), vb(L, q)] => 1.0 for q in 1:K)
    geq[[vE(L)]] = -2.0
    axpy!(T, 1, pmul(μ, geq))
    τ = nothing
    if !finite
        JuMP.@variable(m, τc[1:J, 1:length(w2)])
        τ = [Dict{Mono,Any}(w2[i] => τc[k, i] for i in eachindex(w2)) for k in 1:J]
        for i in K-J+1:K, k in 1:J
            i + k > K || continue
            axpy!(T, -1, pmul(τ[k], Dict{Mono,Any}([vb(L, i), vb(L, i)] => 1.0)))
        end
    end
    # localisers
    g1 = Dict{Mono,Any}([vE(L)] => 2.0)
    for i in 1:l
        g1[[i, i]] = -1.0
    end
    g2 = copy(g1)
    for q in l+1:K
        g2[[vb(L, q), vb(L, q)]] = -1.0
    end
    B0, B1, B2 = sigma0_basis(L), sigma1_basis(L), sigma2_basis(L)
    JuMP.@variable(m, G0v[1:length(B0), 1:length(B0)], PSD)
    JuMP.@variable(m, G1v[1:length(B1), 1:length(B1)], PSD)
    JuMP.@variable(m, G2v[1:length(B2), 1:length(B2)], PSD)
    addI(G, t) = [i == j ? G[i, j] + t : 1.0 * G[i, j] for i in axes(G, 1), j in axes(G, 2)]
    # Gram scaling: basis elements containing h_q carry sqrt(max(1,|λ_q|)) (dissipation scale)
    hs(mono) = prod((sqrt(max(1.0, abs(λ(v - 1, νf)))) for v in mono if v > l + 1); init = 1.0)
    scl(G, Bb) = scale_gram ? [hs(Bb[i]) * hs(Bb[j]) * G[i, j] for i in axes(G, 1), j in axes(G, 2)] : G
    G0 = scl(addI(G0v, tm_), B0)
    G1 = scl(addI(G1v, tm_), B1)
    G2 = addI(G2v, tm_)
    S = Dict{Mono,Any}()
    gram_into!(S, G0, B0)
    for (G, Bb, g) in ((G1, B1, g1), (G2, B2, g2))
        tmp = Dict{Mono,Any}()
        gram_into!(tmp, G, Bb)
        axpy!(S, 1, pmul(tmp, g))
    end
    for mono in union(keys(T), keys(S))
        JuMP.@constraint(m, get(S, mono, 0.0) - get(T, mono, 0.0) == 0)
    end
    if !finite
        # Ω-positivity of A, τ_k ± (k/4)∂_kV, D_{K+1} − 2Σ τ_k
        A = Dict{Mono,Any}(Int[] => a, [vE(L)] => 2c)
        for j in 1:l
            A[[j]] = e[j]
        end
        conds = Any[A]
        for k in 1:J
            g = dV(L, k, e, P, w)
            push!(conds, axpy!(copy(τ[k]), -k / 4, g))
            push!(conds, axpy!(copy(τ[k]), k / 4, g))
        end
        D = Dict{Mono,Any}()
        axpy!(D, -λ(K + 1, νf), A)
        axpy!(D, 1, μ)
        for k in 1:J
            axpy!(D, -2, τ[k])
        end
        push!(conds, D)
        for p in conds
            M, pE = omega_matrix(L, p)
            JuMP.@constraint(m, JuMP.AffExpr(0) + pE >= 0)
            JuMP.@constraint(m, LinearAlgebra.Symmetric(addI(JuMP.AffExpr(0) .+ M, -tm_)) in JuMP.PSDCone())
        end
    end
    if Ufix === nothing
        JuMP.@objective(m, Min, U)
    else
        JuMP.@constraint(m, U == Ufix)
        JuMP.@constraint(m, t <= 1)
        JuMP.@objective(m, Max, t)
    end
    tm = @elapsed JuMP.optimize!(m)
    st = JuMP.termination_status(m)
    val(x) = JuMP.value(x)
    out = (status = st, time = tm, U = val(U), a = val(a), c = val(c), e = val.(e),
        P = Dict(zm[i] => val(pc[i]) for i in eachindex(zm)), μ = Dict(w2[i] => val(μc[i]) for i in eachindex(w2)),
        τ = finite ? nothing : [Dict(w2[i] => val(τ[k][w2[i]]) for i in eachindex(w2)) for k in 1:J],
        w = Dict(j => val(wv[j]) for j in l+1:J), J = J,
        G0 = val.(G0), G1 = val.(G1), G2 = val.(G2), t = Ufix === nothing ? NaN : JuMP.value(tm_),
        n0 = length(B0), nrows = length(union(keys(T), keys(S))), l = l, K = K, finite = finite)
    return out
end

function gram_into!(S::Dict, G, B)
    n = length(B)
    for i in 1:n, j in i:n
        addto!(S, mmul(B[i], B[j]), i == j ? G[i, i] : 2 * G[i, j])
    end
    S
end

# ------------------------------------------------------------------ exact verification
rq(x, den) = Q(round(BigInt, BigFloat(x) * den), den)

"Exact LDLᵀ pivots (rational, no pivoting, symmetric PSD test with zero-pivot handling = fail)."
function ldl_ok(A::Matrix{Q})
    M = copy(A)
    n = size(M, 1)
    minp = nothing
    for k in 1:n
        p = M[k, k]
        p > 0 || return (false, p, k)
        minp = minp === nothing ? p : min(minp, p)
        for i in k+1:n
            iszero(M[i, k]) && continue
            f = M[i, k] / p
            for j in k+1:n
                iszero(M[k, j]) || (M[i, j] -= f * M[k, j])
            end
        end
    end
    return (true, minp, 0)
end

"""
    verify(sol; den, Ucert) -> NamedTuple(ok, ...)

Rationalise (U = Ucert, V, μ, τ, σ1, σ2), then rebuild σ0's Gram EXACTLY from the identity:
each monomial of the exact target T − g1σ1 − g2σ2 is assigned one designated Gram slot of σ0
(the most diagonal pair producing it), all other σ0 entries are rounded. Then every matrix is tested
by exact rational LDL, and the Ω-tests by exact small-matrix LDL. Monomials that no σ0 product can
produce must vanish exactly (checked).
"""
function verify(sol, ν; den = big(10)^9, Ucert)
    L = Layout(sol.l, sol.K)
    l, K = L.l, L.K
    νq = Q(ν)
    U = Q(Ucert)
    a = rq(sol.a, den); c = rq(sol.c, den); e = [rq(x, den) for x in sol.e]
    P = Dict{Mono,Any}(k => rq(v, den) for (k, v) in sol.P)
    μ = Dict{Mono,Any}(k => rq(v, den) for (k, v) in sol.μ)
    w = Dict{Int,Any}(j => rq(v, den) for (j, v) in sol.w)
    J = sol.J
    R = residual(L, νq, U, a, c, e, P, w)
    T = Dict{Mono,Any}(k => Q(v) for (k, v) in R)
    geq = Dict{Mono,Any}([vb(L, q), vb(L, q)] => Q(1) for q in 1:K)
    geq[[vE(L)]] = Q(-2)
    axpy!(T, 1, pmul(μ, geq))
    τ = nothing
    if !sol.finite
        τ = [Dict{Mono,Any}(k => rq(v, den) for (k, v) in sol.τ[kk]) for kk in 1:J]
        for i in K-J+1:K, k in 1:J
            i + k > K || continue
            axpy!(T, -1, pmul(τ[k], Dict{Mono,Any}([vb(L, i), vb(L, i)] => Q(1))))
        end
    end
    g1 = Dict{Mono,Any}([vE(L)] => Q(2))
    for i in 1:l
        g1[[i, i]] = Q(-1)
    end
    g2 = copy(g1)
    for q in l+1:K
        g2[[vb(L, q), vb(L, q)]] = Q(-1)
    end
    B0, B1, B2 = sigma0_basis(L), sigma1_basis(L), sigma2_basis(L)
    G1 = [rq(x, den) for x in (sol.G1 + sol.G1') / 2]
    G2 = [rq(x, den) for x in (sol.G2 + sol.G2') / 2]
    # E·h h monomials can only come from g1σ1's hh block: set that block exactly from T
    n1 = length(B1)
    hpos = l+2:n1                       # positions of h_q in B1
    for ii in hpos, jj in hpos
        mono = sort([vE(L), B1[ii][1], B1[jj][1]])
        coef = Q(get(T, mono, Q(0)))
        # g1σ1 gives 2E·(G1[ii,jj] + G1[jj,ii]) for ii≠jj, 2E·G1[ii,ii] on diagonal
        G1[ii, jj] = ii == jj ? coef / 2 : coef / 4
    end
    rest = Dict{Mono,Any}(k => v for (k, v) in T)
    for (G, Bb, g) in ((G1, B1, g1), (G2, B2, g2))
        tmp = Dict{Mono,Any}()
        gram_into!(tmp, G, Bb)
        axpy!(rest, -1, pmul(tmp, g))
    end
    # σ0 by designated slots
    n0 = length(B0)
    G0 = [rq(x, den) for x in (sol.G0 + sol.G0') / 2]
    slots = Dict{Mono,Vector{Tuple{Int,Int}}}()
    for i in 1:n0, j in i:n0
        push!(get!(slots, mmul(B0[i], B0[j]), Tuple{Int,Int}[]), (i, j))
    end
    cur = Dict{Mono,Any}()
    gram_into!(cur, G0, B0)
    bad = 0
    for mono in union(keys(rest), keys(cur))
        target = Q(get(rest, mono, Q(0)))
        have = Q(get(cur, mono, Q(0)))
        d = target - have
        iszero(d) && continue
        if !haskey(slots, mono)
            bad += 1
            continue
        end
        # designated slot: the pair with the smallest |i−j| (diagonal if available)
        (i, j) = argmin(p -> abs(p[1] - p[2]), slots[mono])
        if i == j
            G0[i, i] += d
        else
            G0[i, j] += d / 2
            G0[j, i] += d / 2
        end
    end
    bad == 0 || return (ok = false, why = "$bad unrepresentable monomials with nonzero exact coefficient")
    # recheck identity exactly
    chk = Dict{Mono,Any}()
    gram_into!(chk, G0, B0)
    for (G, Bb, g) in ((G1, B1, g1), (G2, B2, g2))
        tmp = Dict{Mono,Any}()
        gram_into!(tmp, G, Bb)
        axpy!(chk, 1, pmul(tmp, g))
    end
    axpy!(chk, -1, T)
    all(iszero, values(chk)) || return (ok = false, why = "identity defect after reconstruction")
    t0 = time()
    ok0 = ldl_ok(G0); ok1 = ldl_ok(G1); ok2 = ldl_ok(G2)
    oks = (ok0[1], ok1[1], ok2[1])
    omega_ok = true
    if !sol.finite
        A = Dict{Mono,Any}(Int[] => a, [vE(L)] => 2c)
        for j in 1:l
            A[[j]] = e[j]
        end
        conds = Any[A]
        for k in 1:J
            g = dV(L, k, e, P, w)
            push!(conds, axpy!(copy(τ[k]), -Q(k, 4), g))
            push!(conds, axpy!(copy(τ[k]), Q(k, 4), g))
        end
        D = Dict{Mono,Any}()
        axpy!(D, -λ(K + 1, νq), A)
        axpy!(D, 1, μ)
        for k in 1:J
            axpy!(D, -2, τ[k])
        end
        push!(conds, D)
        for p in conds
            M, pE = omega_matrix(L, p)
            Mq = Matrix{Q}(Q.(M))
            omega_ok &= (Q(pE) >= 0) && (ldl_ok(Mq)[1] || psd_semidef(Mq))
        end
        omega_ok &= 4 * νq * (K + 1)^2 >= 3       # −λ_q increasing for q ≥ K+1
        omega_ok &= K >= max(2l, l + J)
    end
    return (ok = all(oks) && omega_ok, grams = oks, omega = omega_ok, minpiv0 = Float64(ok0[2]),
        U = U, ldl_s = time() - t0)
end

"Exact PSD test allowing exact zero rows (e.g. a τ_k that vanishes): drop zero rows/cols then LDL."
function psd_semidef(M::Matrix{Q})
    keep = [i for i in 1:size(M, 1) if any(!iszero, M[i, :])]
    isempty(keep) && return true
    ldl_ok(M[keep, keep])[1]
end

end # module
