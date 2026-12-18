# Quadratic joint head/tail lower bounds on mean dissipation for 2D Kolmogorov flow
# (agent_reports/12_joint_tail_closed_certificates_astra.md, scripts/astra_joint_tail/{optimize,verify}.py).
#
# Model: ν = 1/30, f = sin(4y) e_x on the mean-zero 2π-square, spatial averages ⟨·,·⟩.
# Lower bound L on the long-time mean of ν‖∇u‖² from
#     V = a E(u) + d Z(u) + e E(x) + t Z(x) + ⟨w, x⟩,   w = e_x Σ_{j=4,12,20,…≤K} w_j sin(jy),
# x = P_K u (square |k_x|,|k_y| ≤ K), y = u − x, residual ν‖∇u‖² − L − V̇ (+ 2μW, W = Z − 16E).
#
# Report-12 velocity coordinates: mode k = (i, b) (half plane) carries u_k = c_k (b, −i) (un-normalised
# transverse vector, |(b,−i)|² = λ = i² + b²).  Chain blocks are indexed by (i, b mod 4); in verify.py
# entries are  Q_ll = λ·D(λ),  Q_lm = w_j j i (b_l + b_m)/4  (j = |b_l − b_m|), and the quadratic form is
# 2 Re Σ_{l,m} Q_lm conj(c_l) c_m.  See test/test_kolmo_headtail.jl for the map to kolmogorov.jl.
module KolmoQuadratic

using LinearAlgebra, Printf
import JuMP
const MOI = JuMP.MOI

export exact_lower, check_lower, upper_joint, joint_witness, gal_upper, search_joint, rationalize_verify,
    load_solutions, exact_decimal, freqs, report12_form, reproduce

const Q = Rational{BigInt}
const ν = Q(1, 30)

freqs(K) = collect(4:8:K)

# ---------------------------------------------------------------------------------------------
# exact decimal / minimal JSON (numbers kept as exact rationals of their decimal text)

"Exact rational value of a decimal literal such as \"-1.95e-14\"."
function exact_decimal(s::AbstractString)::Q
    m = match(r"^([+-]?)(\d*)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$", strip(s))
    m === nothing && error("not a decimal: $s")
    ip = m[2]; fp = m[3] === nothing ? "" : m[3]
    digits = parse(BigInt, isempty(ip * fp) ? "0" : ip * fp)
    ex = (m[4] === nothing ? 0 : parse(Int, m[4])) - length(fp)
    v = ex >= 0 ? Q(digits * big(10)^ex) : digits // big(10)^(-ex)
    m[1] == "-" ? -v : v
end

function _json(s, i)
    while isspace(s[i]); i += 1; end
    if s[i] == '{'
        d = Dict{String,Any}(); i += 1
        while true
            while isspace(s[i]); i += 1; end
            s[i] == '}' && return d, i + 1
            k, i = _json(s, i)
            while isspace(s[i]) || s[i] == ':'; i += 1; end
            v, i = _json(s, i)
            d[k] = v
            while isspace(s[i]) || s[i] == ','; i += 1; end
        end
    elseif s[i] == '"'
        j = findnext('"', s, i + 1)
        return s[i+1:j-1], j + 1
    else
        j = i
        while j <= lastindex(s) && (isdigit(s[j]) || s[j] in "+-.eE"); j += 1; end
        return exact_decimal(s[i:j-1]), j
    end
end

"solutions.json → Dict(K => Dict(mode => Dict(key => exact rational)))."
function load_solutions(path)
    raw, _ = _json(read(path, String), 1)
    Dict(parse(Int, K) => Dict(mode => Dict{String,Q}(k => v for (k, v) in z) for (mode, z) in row)
         for (K, row) in raw)
end

# ---------------------------------------------------------------------------------------------
# exact lower bound (port of verify.py `lower`)

"30·(#, Σλ, Σλ²) over all retained wavevectors (both half planes)."
function sums(K)
    l = [x * x + y * y for x in -K:K for y in -K:K if x != 0 || y != 0]
    big(30) * length(l), big(30) * sum(big, l), big(30) * sum(big(a)^2 for a in l)
end

"Rows of chain block (i, residue): retained ys (≡ residue mod 4) and omitted neighbours (joint only)."
function chain_rows(K, residue, joint)
    lo = [y for y in -K:K if mod(y, 4) == residue]
    hi = joint ? sort!(unique!([y + s * j for y in lo for s in (-1, 1) for j in freqs(K) if abs(y + s * j) > K])) : Int[]
    lo, hi
end

"Exact positive definiteness by Gaussian elimination (all pivots > 0)."
function positive_definite!(A::Matrix{Q})
    n = size(A, 1)
    for i in 1:n
        A[i, i] > 0 || return false
        for j in i+1:n
            iszero(A[i, j]) && continue
            f = A[i, j] / A[i, i]
            for l in j:n
                iszero(A[i, l]) || (A[j, l] -= f * A[i, l])
            end
        end
    end
    true
end

getq(z, k) = Q(get(z, k, 0))
infer_mode(z) = haskey(z, "mu") || haskey(z, "e") ? :joint : (getq(z, "d") >= 0 ? :sign : :free)

struct CertFailure <: Exception
    msg::String
end

"""
    exact_lower(K, z; mode) -> certified value (Rational{BigInt})

Faithful port of verify.py `lower`: exact rational check of all scalar conditions, the two cones,
every chain block (i, residue), i = 1..K, by exact elimination, and the shear Schur complement.
Throws `CertFailure` if any check fails (including value < z["L"]).
"""
function exact_lower(K, z::AbstractDict; mode = infer_mode(z))
    ok, val, msg = check_lower(K, z; mode)
    ok || throw(CertFailure(msg))
    val
end

function check_lower(K, z::AbstractDict; mode = infer_mode(z))
    K >= 4 && mode in (:joint, :free, :sign) || return false, nothing, "bad cutoff or mode"
    joint = mode == :joint
    a, d = getq(z, "a"), getq(z, "d")
    (a > -1 && (mode == :free || d >= 0)) || return false, nothing, "a ≤ −1 or d < 0"
    w = Dict(j => getq(z, "w$j") for j in freqs(K))
    e, t, p, r, h, mu = (getq(z, k) for k in ("e", "t", "p", "r", "h", "mu"))
    !joint && !all(iszero, (e,t,p,r,h,mu)) && return false, nothing, "joint-only parameters"
    C = sum(j * abs(v) / 2 for (j, v) in w)
    if joint
        n, b, c = sums(K)
        min(mu, h, p, r) >= 0 || return false, nothing, "negative slack"
        q = n * e^2 + 2b * e * t + c * t^2
        (h^2 >= q && p * r >= q) || return false, nothing, "strain cone"
    end
    D(l, high = false) = (B = ν * l * (1 + a + d * l) + mu * (l - 16);
                          high ? B - C - h - r : B + ν * l * (e + t * l) - p)
    joint && !(D((K + 1)^2, true) > 0) && return false, nothing, "tail scalar test"
    all(D(j * j) > 0 for j in 1:K) || return false, nothing, "shear diagonal"
    for i in 1:K, residue in 0:3
        lo, hi = chain_rows(K, residue, joint)
        ys = vcat(hi, lo); nh = length(hi); n = length(ys)
        A = zeros(Q, n, n)
        for l in 1:n
            y = ys[l]; lam = i * i + y * y
            A[l, l] = lam * D(lam, l <= nh)
            for m in max(l + 1, nh + 1):n
                bm = ys[m]; j = abs(bm - y)
                haskey(w, j) && (A[l, m] = A[m, l] = w[j] * j * i * (bm + y) / 4)
            end
        end
        positive_definite!(A) || return false, nothing, "chain block ($i,$residue)"
    end
    val = -w[4] / 2 - sum((ν * j * j * v - (a + e + 16 * (d + t)) * (j == 4))^2 / (8 * D(j * j)) for (j, v) in w)
    val >= getq(z, "L") || return false, val, "value below L"
    true, val, ""
end

# ---------------------------------------------------------------------------------------------
# dual witnesses (ports of verify.py `upper` and `gal_upper`)

fl(z, k) = Float64(get(z, k, 0))

"Float scaled chain block D⁻¹QD⁻¹ (optimize.py `chain`, rows lo then hi)."
function float_chain(K, i, residue, z, joint)
    lo, hi = chain_rows(K, residue, joint)
    ys = vcat(lo, hi); n = length(ys)
    a, d, mu, e, t, p, r, h = (fl(z, k) for k in ("a", "d", "mu", "e", "t", "p", "r", "h"))
    w = Dict(j => fl(z, "w$j") for j in freqs(K))
    C = joint ? sum(j * (haskey(z, "b$j") ? fl(z, "b$j") : abs(w[j])) / 2 for j in freqs(K)) : 0.0
    D(l, out) = (B = l / 30 * (1 + a + l * d) + mu * (l - 16); out ? B - C - h - r : B + l / 30 * (e + l * t) - p)
    A = zeros(n, n)
    for l in 1:n
        y = ys[l]; lam = i * i + y * y
        A[l, l] = D(lam, l > length(lo)) / lam
        for k in 1:min(l - 1, length(lo))
            b = ys[k]; j = abs(y - b)
            haskey(w, j) && (A[l, k] = A[k, l] = w[j] * (j * i * (y + b) / (4 * lam * (i * i + b * b))))
        end
    end
    A, lo, hi
end

"verify.py `upper`: rational dual upper bound on the joint programme; returns (I, ratio)."
function upper_joint(K, z)
    w = joint_witness(K, z)
    w.I, w.ratio
end

"""Expose the reconstructed chain and scalar tail slack used by the exact quadratic upper test."""
function joint_witness(K, z)
    A, lo, hi = float_chain(K, 1, 0, z, true)
    ev = eigen(Symmetric(A)).vectors[:, 1]
    e0 = ev[findfirst(==(0), lo)]
    v = Dict{Int,Q}(y => round(BigInt, 1e19 * t / e0) // (big(10)^19 * (1 + y * y)) for (y, t) in zip(vcat(lo, hi), ev))
    moments(keys) = [sum(Q(1 + y * y)^(i + 1) * v[y]^2 for y in keys) for i in 0:2]
    X0, X1, X2 = moments(lo)
    chainY0, Y1, Y2 = moments(hi)
    Y0 = chainY0
    loset = Set(lo); fr = freqs(K)
    slope = Dict(j => sum((j * (2y + j) * v[y] * v[y+j] for y in keys(v) if haskey(v, y + j) && (y in loset || (y + j) in loset)); init = Q(0)) for j in fr)
    n, b, c = sums(K)
    lm = (K + 1)^2
    function state(B)
        alpha = Dict(j => (Int(j == 4) - B * (slope[j] + j * Y0)) / (ν * j * j) for j in fr)
        Xs = [B * q + sum(Q(j)^(2i) * al^2 / 2 for (j, al) in alpha) for (i, q) in zip(0:2, (X0, X1, X2))]
        alpha[4] / 2, Xs...
    end
    for attempt in 1:12
        left, right = Q(0), Q(2)
        for _ in 1:65
            B = (left + right) / 2
            I_, X, A_, D_ = state(B)
            ν * (A_ + B * Y1) > I_ ? (right = B) : (left = B)
        end
        B = left
        I, X, A_, D_ = state(B)
        Y = B * Y0
        E, T = ν * A_ - I, ν * D_ - 16I
        slack = I - ν * (A_ + B * Y1)
        (slack >= 0 && ν * (D_ + B * Y2) - 16I + lm * slack <= 0) || error("upper: slack test")
        A_ + B * Y1 + (1 - Q(16, lm)) * slack / ν <= 16 * (X + Y) || error("upper: W test")
        # ‖νAx − f‖² ≤ … : P‖νAx−f‖² ≤ 30(X+Y)² absorbs the arbitrary H (ratio < 1)
        ratio = A_ * (ν^2 * D_ - 32ν * I + Q(1, 2)) / (30 * (X + Y)^2)
        ratio < 1 || error("upper: H test")
        dual = (c * E^2 - 2b * E * T + n * T^2) / (n * c - b^2)
        if dual <= 4X * Y
            alpha = Dict(j => (Int(j == 4) - B * (slope[j] + j * Y0)) / (ν * j * j) for j in fr)
            return (; I, ratio, B, v, alpha, extra = B * (Y0 - chainY0), lm, slack)
        end
        inc = (dual / (4X) - Y) / B * Q(10001, 10000)
        Y0 += inc; Y1 += inc * lm; Y2 += inc * lm^2
    end
    error("upper: no feasible tail mass")
end

"verify.py `gal_upper`: rational dual upper bound for the Galerkin programmes (mode :free / :sign)."
function gal_upper(K, mode, z)
    fr = freqs(K)
    function ray(i, residue)
        A, ys, _ = float_chain(K, i, residue, z, false)
        ev = eigen(Symmetric(A)).vectors[:, 1]
        v = Dict{Int,Q}(y => round(BigInt, 1e18 * t) // (big(10)^18 * (i * i + y * y)) for (y, t) in zip(ys, ev))
        vcat([sum(Q(i * i + y * y)^a * t^2 for (y, t) in v) for a in (2, 3)],
             [sum((j * i * (2y + j) * v[y] * v[y+j] for y in keys(v) if haskey(v, y + j)); init = Q(0)) for j in fr])
    end
    lo = ray(1, 0); hi = ray(K, mod(K, 4))
    function trial(r)
        A, D, s... = lo .+ r .* hi
        B = (s[1] / (32ν) - ν * A) / sum(t^2 / (2ν * j^2) for (t, j) in zip(s, fr))
        B *= 1 - Q(1, 10^15)
        B > 0 || error("gal_upper: B ≤ 0")
        alpha = Dict(j => (Int(j == 4) - B * t) / (ν * j * j) for (j, t) in zip(fr, s))
        I = alpha[4] / 2
        E = ν * (B * A + sum(Q(j)^2 * t^2 / 2 for (j, t) in alpha)) - I
        T = ν * (B * D + sum(Q(j)^4 * t^2 / 2 for (j, t) in alpha)) - 16I
        I, E, T
    end
    l, r = Q(0), Q(10)
    if mode == :free
        for _ in 1:90
            m = (l + r) / 2
            _, E, T = trial(m)
            T > 16E ? (r = m) : (l = m)
        end
    end
    I, E, T = trial(l)
    (E <= 0 && T <= E) || error("gal_upper: dual cone")
    mode == :free && !(T >= 2K^2 * E) && error("gal_upper: corner")
    I
end

# ---------------------------------------------------------------------------------------------
# numerical search (MOSEK via JuMP), all chain blocks imposed (no active-set)

"""
    search_joint(K; mode = :joint, optimizer, silent = true) -> (z::Dict{String,Float64}, time)

The report-12 programme with H = 0: maximise L over (a, d, w_j[, μ, e, t, p, r, h, b_j]).
"""
function search_joint(K; mode = :joint, optimizer, silent = true, margin = 0.0)
    joint = mode == :joint
    fr = freqs(K)
    m = JuMP.Model(optimizer)
    silent && JuMP.set_silent(m)
    JuMP.@variable(m, L); JuMP.@variable(m, a); JuMP.@variable(m, d)
    w = Dict(j => JuMP.@variable(m, base_name = "w$j") for j in fr)
    mode == :free || JuMP.@constraint(m, d >= 0)
    if joint
        JuMP.@variable(m, mu >= 0); JuMP.@variable(m, e); JuMP.@variable(m, t)
        JuMP.@variable(m, p >= 0); JuMP.@variable(m, r >= 0); JuMP.@variable(m, h >= 0)
        b = Dict(j => JuMP.@variable(m, base_name = "b$j") for j in fr)
        for j in fr
            JuMP.@constraint(m, b[j] >= w[j]); JuMP.@constraint(m, b[j] >= -w[j])
        end
        C = sum(j * b[j] / 2 for j in fr)
        lam = [x * x + y * y for x in -K:K for y in -K:K if x != 0 || y != 0]
        N = length(lam); mean = sum(lam) / N; sd = sqrt(sum((l - mean)^2 for l in lam) / N)
        f = sqrt(30N)
        v1 = JuMP.@expression(m, f * (e + mean * t)); v2 = JuMP.@expression(m, f * sd * t)
        JuMP.@constraint(m, [h, v1, v2] in JuMP.SecondOrderCone())
        JuMP.@constraint(m, [p, r / 2, v1, v2] in JuMP.RotatedSecondOrderCone())
    else
        mu = e = t = p = r = h = C = 0.0
    end
    D(l, out = false) = (B = l / 30 * (1 + a + l * d) + mu * (l - 16); out ? B - C - h - r : B + l / 30 * (e + l * t) - p)
    joint && JuMP.@constraint(m, D((K + 1)^2, true) >= margin)
    for j in 1:K
        JuMP.@constraint(m, D(j * j) >= margin)
    end
    nf = length(fr)
    S = Matrix{JuMP.AffExpr}(undef, nf + 1, nf + 1)
    S .= JuMP.AffExpr(0)
    S[1, 1] = -L - w[4] / 2
    for (k, j) in enumerate(fr)
        S[k+1, k+1] = D(j * j)
        S[1, k+1] = S[k+1, 1] = (j * j / 30 * w[j] - (a + e + 16 * (d + t)) * (j == 4)) / (2sqrt(2))
    end
    JuMP.@constraint(m, LinearAlgebra.Symmetric(S) in JuMP.PSDCone())
    for i in 1:K, residue in 0:3
        lo, hi = chain_rows(K, residue, joint)
        ys = vcat(lo, hi); n = length(ys)
        M = Matrix{JuMP.AffExpr}(undef, n, n); M .= JuMP.AffExpr(0)
        for l in 1:n
            y = ys[l]; lm = i * i + y * y
            M[l, l] = D(lm, l > length(lo)) / lm - margin
            for k in 1:min(l - 1, length(lo))
                bb = ys[k]; j = abs(y - bb)
                haskey(w, j) && (M[l, k] = M[k, l] = w[j] * (j * i * (y + bb) / (4 * lm * (i * i + bb * bb))))
            end
        end
        JuMP.@constraint(m, LinearAlgebra.Symmetric(M) in JuMP.PSDCone())
    end
    JuMP.@objective(m, Max, L)
    t0 = time()
    JuMP.optimize!(m)
    el = time() - t0
    st = JuMP.termination_status(m)
    z = Dict{String,Float64}("L" => JuMP.value(L), "a" => JuMP.value(a), "d" => JuMP.value(d))
    for j in fr
        z["w$j"] = JuMP.value(w[j])
    end
    if joint
        for (k, v) in (("mu", mu), ("e", e), ("t", t), ("p", p), ("r", r), ("h", h))
            z[k] = JuMP.value(v)
        end
        for j in fr
            z["b$j"] = JuMP.value(b[j])
        end
    end
    (z = z, time = el, status = st)
end

"Smallest rational ≥ √q with denominator 10^digits (q ≥ 0 rational)."
function sqrt_up(q::Q; digits = 30)
    s = big(10)^digits
    x = isqrt(ceil(BigInt, q * s^2)) // s
    while x^2 < q
        x += 1 // s
    end
    x
end

"""
    rationalize_verify(K, zf; mode) -> (z::Dict{String,Q}, value, δ)

Float proposal → exact rationals (Float64 values are taken exactly; negative slacks clipped to 0;
h, r raised to satisfy the strain cones exactly), L set to the exact Schur value; if a strict check
fails, a is raised by the smallest δ (geometric search from 10⁻¹⁶, then bisection) for which
`check_lower` passes (raising a raises every diagonal). Returns (z, value, δ).
"""
function rationalize_verify(K, zf::AbstractDict; mode = :joint, maxbump = 14)
    z = Dict{String,Q}(k => Q(v) for (k, v) in zf if !startswith(k, "b"))
    mode == :free || (z["d"] = max(z["d"], Q(0)))
    if mode == :joint
        for k in ("mu", "p", "r", "h")
            z[k] = max(z[k], Q(0))
        end
        n, b, c = sums(K)
        q = n * z["e"]^2 + 2b * z["e"] * z["t"] + c * z["t"]^2
        z["h"] = max(z["h"], sqrt_up(q))
        if z["p"] * z["r"] < q
            z["p"] = max(z["p"], Q(1, big(10)^30))
            z["r"] = max(z["r"], q / z["p"])
        end
    end
    a0 = z["a"]
    function try_δ(δ)
        zz = copy(z); zz["a"] = a0 + δ; zz["L"] = Q(-10)
        ok, val, _ = check_lower(K, zz; mode)
        ok && (zz["L"] = val)
        ok, zz, val
    end
    ok, zz, val = try_δ(Q(0))
    ok && return zz, val, Q(0)
    lo = Q(0)
    hi = Q(1, big(10)^16)
    for _ in 1:maxbump
        ok, zz, val = try_δ(hi)
        ok && break
        lo, hi = hi, 4hi
    end
    ok || error("rationalize_verify: no exact certificate after bumps")
    for _ in 1:12           # shrink the bump: bisection on the smallest passing δ
        mid = (lo + hi) / 2
        ok2, _, _ = try_δ(mid)
        ok2 ? (hi = mid) : (lo = mid)
    end
    ok, zz, val = try_δ(hi)
    return zz, val, hi
end

# ---------------------------------------------------------------------------------------------
# the report-12 quadratic form as a polynomial in kolmogorov.jl vorticity coordinates

"""
    report12_form(K, half, z; slack = true, tailtail = false) -> Dict{Vector{Int},Q}

Polynomial in kolmogorov.jl coordinates (re a_k = z[idx], im a_k = z[idx+m], `half` = P.modes) of the
report-12 matrix in (1, x, y), via the map c_k = i a_k/λ_k (velocity coefficient on (k_y, −k_x)):
2 Re Σ Q_lm conj(c_l)c_m = 2 Σ Q_lm/(λ_lλ_m)(re_l re_m + im_l im_m);  shear ⟨sin(jy)e_x, u⟩ = −re_{(0,j)}/j.
`slack = false` drops −p, −(C+h+r) from the diagonals; `tailtail = true` adds the exact tail–tail shear
entries (which the report replaces by −C on the tail diagonal).
"""
function report12_form(K, half, z; slack = true, tailtail = false)
    m = length(half)
    idx = Dict(k => i for (i, k) in enumerate(half))
    a, d, e, t, p, r, h, mu = (getq(z, k) for k in ("a", "d", "e", "t", "p", "r", "h", "mu"))
    w = Dict(j => getq(z, "w$j") for j in freqs(K))
    C = sum(j * abs(v) / 2 for (j, v) in w)
    ret(k) = abs(k[1]) <= K && abs(k[2]) <= K
    out = Dict{Vector{Int},Q}()
    add!(mono, c) = (iszero(c) || (out[sort(mono)] = get(out, sort(mono), Q(0)) + c))
    add!(Int[], -getq(z, "L") - w[4] / 2)
    for (j, v) in w
        lin = ν * j * j * v - (a + e + 16 * (d + t)) * (j == 4)
        add!([idx[(0, j)]], -lin / j)
    end
    for (s, k) in enumerate(half)
        lam = k[1]^2 + k[2]^2
        B = ν * lam * (1 + a + d * lam) + mu * (lam - 16)
        Dv = ret(k) ? B + ν * lam * (e + t * lam) - (slack ? p : 0) : B - (slack ? C + h + r : 0)
        add!([s, s], 2Dv / lam); add!([s + m, s + m], 2Dv / lam)
    end
    for (s, k) in enumerate(half), (j, v) in w
        k[1] >= 1 || continue
        k2 = (k[1], k[2] + j)
        haskey(idx, k2) || continue
        (ret(k) || ret(k2) || tailtail) || continue
        s2 = idx[k2]
        Qlm = v * j * k[1] * (k[2] + k2[2]) / 4
        c = 4Qlm / ((k[1]^2 + k[2]^2) * (k2[1]^2 + k2[2]^2))   # 2 (conjugates) × 2 (l,m and m,l)
        add!([s, s2], c); add!([s + m, s2 + m], c)
    end
    filter!(p -> !iszero(p.second), out)
end

# ---------------------------------------------------------------------------------------------
"""
    reproduce(Ks; modes, optimizer, digits = 18) -> Vector of NamedTuples

search → rationalise → exact verify for each (K, mode); the certified L is the exact Schur value
floored to `digits` decimals (still certified since `check_lower` only needs value ≥ L), re-verified.
Also runs the rational dual witness (`upper_joint` / `gal_upper`) on the new proposal.
"""
function reproduce(Ks; modes = (:free, :sign, :joint), optimizer, digits = 18)
    rows = []
    for K in Ks, mode in modes
        r = search_joint(K; mode, optimizer)
        tv = @elapsed begin
            z, val, δ = rationalize_verify(K, r.z; mode)
            z["L"] = floor(BigInt, val * big(10)^digits) // big(10)^digits
            certified = exact_lower(K, z; mode)       # = val; re-checks value ≥ L
        end
        tu = @elapsed up = mode == :joint ? upper_joint(K, z)[1] : gal_upper(K, mode, z)
        push!(rows, (; K, mode, L = z["L"], value = certified, upper = up, δ, search_time = r.time,
                     verify_time = tv, upper_time = tu, status = r.status, z))
    end
    rows
end

end # module
