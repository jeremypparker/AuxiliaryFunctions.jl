# Lorenz-96 local certificate models built on LocalSOS.
#
# Lattice convention: site k ∈ ℤ, ẋ_k = (x_{k+1} − x_{k−2}) x_{k−1} − x_k + F. On a ring of n sites site k is the
# package variable x_{mod(k,n)+1}, so the defect observable x_1² of examples/problems/lorenz96.jl is site 0.
#
# Scaling: by default all models work in y = x/F (ẏ = F(y_{k+1}−y_{k−2})y_{k−1} − y_k + 1); every quadratic
# observable picks up a factor F², so the bound in original units is `scale * objective` with scale = F².
#
# Shift convention: (S p)(x) = p with every site label increased by one (shiftp(p, 1)).

isdefined(@__MODULE__, :LocalSOS) || include(joinpath(@__DIR__, "LocalSOS.jl"))
using .LocalSOS
const LS = LocalSOS
const Q = LS.Q
using Printf

sites(a, b) = collect(a:b)

# =========================================================================================
# 1. Defect observable x_0² with V = a·E + v(x_W)  (review §B3, explicit completion)
# =========================================================================================
"""
    defect_head(n; W, vdeg, F = 8)

V = a Σ x_i²/2 + v, v a generic polynomial of degree 1..vdeg (no constant) on sites W.
Every site outside I = {0} ∪ vars(L_f v) contributes a(x_i − F/2)² − aF²/4 and is eliminated exactly,
so the only n-dependence is the objective U = U_h + (n − |I|)·a·F²/4.
Head SOS: U_h − x_0² − L_f v + a Σ_{i∈I}(x_i² − F x_i).
"""
function defect_head(n; W = [0], vdeg = 1, F = 8, scaled = true)
    dyn = LS.l96dyn(F; scaled); γ = dyn.γ
    M = LS.DModel()
    Uh = LS.newvar!(M, "U_h"); a = LS.newvar!(M, "a")
    v, vid = vdeg == 0 ? (LS.APoly(), Dict()) : LS.generic!(M, LS.monomials(W, 1:vdeg), "v")
    Lv = LS.alie(v, dyn)
    I = sort!(unique(vcat([0], LS.avars(Lv))))
    R = LS.aadd(LS.avar(LS.constp(1), Uh), LS.aconst(LS.Poly([0, 0] => -1)), LS.ascale(Lv, -1))
    for i in I
        LS.aadd!(R, LS.avar(LS.Poly([i, i] => 1, [i] => -γ), a))
    end
    P = LS.SOSProblem(M)
    LS.addsos!(P, "head", R)
    P.obj[Uh] = 1; P.obj[a] = Q(n - length(I)) * γ^2 // 4
    P.lb[a] = 0.0
    (; P, I, Uh, a, v, vid, n, F, W, vdeg, dyn, scale = dyn.scale)
end


"Analytic optimum of the v = 0 head: U = F²(√n + 1)²/4 at a = 1 + 1/√n."
completion_baseline(n; F = 8) = F^2 * (sqrt(n) + 1)^2 / 4

# =========================================================================================
# 2. Spatial flux certificate for a spatially averaged observable  (review §B3)
# =========================================================================================
"""
    flux_cert(phi; w, vdeg, F = 8, jdeg = vdeg + 1)

Φ = n⁻¹ Σ_i S^i φ. V = n⁻¹ Σ_i S^i v with v generic of degree ≤ vdeg (no constant) on sites 0..w−1;
flux j generic of degree ≤ jdeg on sites −2..w−1. Window residual
    r = U − φ − L_f v + j − S j      (sites −2..w)
must be SOS. Summing S^i r over the ring kills j − Sj and gives n(U − Φ − L_f V).
"""
function flux_cert(phi::LS.Poly; w, vdeg, F = 8, jdeg = vdeg + 1, jsites = sites(-2, w - 1), scaled = true)
    dyn = LS.l96dyn(F; scaled)
    M = LS.DModel()
    U = LS.newvar!(M, "U")
    v, _ = LS.generic!(M, LS.monomials(sites(0, w - 1), 1:vdeg), "v")
    j, _ = LS.generic!(M, LS.monomials(jsites, 1:jdeg), "j")
    r = LS.aadd(LS.avar(LS.constp(1), U), LS.aconst(LS.pscale(phi, -1)), LS.ascale(LS.alie(v, dyn), -1),
                j, LS.ascale(LS.ashift(j, 1), -1))
    P = LS.SOSProblem(M)
    LS.addsos!(P, "window", r)
    P.obj[U] = 1
    (; P, U, v, j, r, w, vdeg, jdeg, F, phi, dyn, scale = dyn.scale)
end
phi_diffsq() = LS.Poly([0, 0] => 1, [-1, 0] => -2, [-1, -1] => 1)    # (x_0 − x_{−1})²
phi_energy() = LS.Poly([0, 0] => 1 // 2)                              # x_0²/2

# =========================================================================================
# 3. Defect with a translation-invariant bulk + one exceptional head (review §B3 last paragraph)
# =========================================================================================
"""
    defect_bulk_head(n; wb, bdeg, H = (h0, h1), Wh, hdeg, F = 8, bulk = :general)

V = Σ_{i∈ℤ_n} S^i v_b + v_h. Bulk windows i ∉ H carry r_b = c − L_f v_b + j − S j (SOS, one certificate).
Head residual R_h = U_h − x_0² − Σ_{i=h0}^{h1} S^i L_f v_b − L_f v_h + S^{h0} j − S^{h1+1} j (SOS).
Ring identity: U − x_0² − L_f V = Σ_{i∉H} S^i r_b + R_h with U = U_h + c(n − |H|).
`bulk = :energy` restricts v_b = a x_0²/2 (reproduces the explicit completion family).
"""
function defect_bulk_head(n; wb = 1, bdeg = 2, H = (-2, 2), Wh = [0], hdeg = 1, F = 8, bulk = :general,
                          jdeg = bdeg + 1, scaled = true)
    dyn = LS.l96dyn(F; scaled)
    M = LS.DModel()
    Uh = LS.newvar!(M, "U_h"); c = LS.newvar!(M, "c")
    if bulk == :energy
        a = LS.newvar!(M, "a")
        vb = LS.avar(LS.Poly([0, 0] => 1 // 2), a)
    else
        vb, _ = LS.generic!(M, LS.monomials(sites(0, wb - 1), 1:bdeg), "vb")
    end
    j, _ = LS.generic!(M, LS.monomials(sites(-2, wb - 1), 1:jdeg), "j")
    vh = hdeg == 0 ? LS.APoly() : LS.generic!(M, LS.monomials(Wh, 1:hdeg), "vh")[1]
    Lvb = LS.alie(vb, dyn)
    rb = LS.aadd(LS.avar(LS.constp(1), c), LS.ascale(Lvb, -1), j, LS.ascale(LS.ashift(j, 1), -1))
    h0, h1 = H
    Rh = LS.aadd(LS.avar(LS.constp(1), Uh), LS.aconst(LS.Poly([0, 0] => -1)), LS.ascale(LS.alie(vh, dyn), -1),
                 LS.ashift(j, h0), LS.ascale(LS.ashift(j, h1 + 1), -1))
    for i in h0:h1
        LS.aadd!(Rh, LS.ashift(Lvb, i), -1)
    end
    P = LS.SOSProblem(M)
    LS.addsos!(P, "bulk", rb)
    LS.addsos!(P, "head", Rh)
    nH = h1 - h0 + 1
    P.obj[Uh] = 1; P.obj[c] = Q(n - nH)
    (; P, Uh, c, vb, j, vh, rb, Rh, H, nH, n, F, dyn, scale = dyn.scale)
end

# =========================================================================================
# 4. Defect with global sensors: V = n·g(ε) + Σ_i S^i v_b + v_h,  ε = E/n, μ = Σx/n
# =========================================================================================
const EPS = LS.SVAR    # ε = Σ y_i² / (2n)   (weighted degree 2)
const MU = LS.TVAR     # μ = Σ y_i / n
sensor_weight(k) = k == EPS ? 2 : 1

"""
    defect_sensor(n; wb, bdeg, Wh, hdeg, gdeg = 2, F = 8)

V = n g(E/n) + Σ_i S^i v_b + v_h. Since L_f E = −Σy² + γΣy, the nonlocal part contributes per site
g'(ε)(y_i² − γ y_i) with the *global* scalars ε, μ as parameters. The exact sensor identities
Σ_i (y_i² − 2ε) = 0 and Σ_i (y_i − μ) = 0 are used with multipliers λ1(ε, μ), λ2(ε, μ) shared by all
sites. Every window is then a polynomial in (window sites, ε, μ), positive on {2ε − μ² ≥ 0, ε ≥ 0}
(the image of ℝⁿ), independent of n:
  bulk  r_b = c + g'(ε)(y_0² − γ y_0) + λ1 (y_0² − 2ε) + λ2 (y_0 − μ) − L_f v_b + j − S j
  head  R_h = U_h − y_0² + Σ_{i∈H}[g'(ε)(y_i² − γ y_i) + λ1(y_i² − 2ε) + λ2(y_i − μ) − S^i L_f v_b]
              − L_f v_h + S^{h0} j − S^{h1+1} j
U = U_h + c (n − |H|).  H defaults to the stencil of Wh.
"""
function defect_sensor(n; wb = 1, bdeg = 2, Wh = collect(-2:2), hdeg = 1, gdeg = 2, F = 8, scaled = true,
                       H = (minimum(Wh) - 2, maximum(Wh) + 1), λdeg = 2 * gdeg - 2, jdeg = bdeg + 1,
                       observable = :x0sq, cap = false, capdeg = 1)
    dyn = LS.l96dyn(F; scaled); γ = dyn.γ
    M = LS.DModel()
    Uh = LS.newvar!(M, "U_h"); c = LS.newvar!(M, "c")
    # g'(ε) = Σ_{k=1}^{gdeg} k g_k ε^{k−1}
    gp = LS.APoly()
    for k in 1:gdeg
        z = LS.newvar!(M, "g$k")
        LS.aadd!(gp, LS.avar(LS.Poly(fill(EPS, k - 1) => k), z))
    end
    sens = [EPS, MU]
    λ1 = λdeg >= 0 ? LS.generic!(M, LS.wmonomials(sens, λdeg, sensor_weight), "λ1")[1] : LS.APoly()
    λ2 = λdeg >= 0 ? LS.generic!(M, LS.wmonomials(sens, λdeg + 1, sensor_weight), "λ2")[1] : LS.APoly()
    vb = bdeg == 0 ? LS.APoly() : LS.generic!(M, LS.monomials(sites(0, wb - 1), 1:bdeg), "vb")[1]
    j = bdeg == 0 ? LS.APoly() : LS.generic!(M, LS.monomials(sites(-2, wb - 1), 1:jdeg), "j")[1]
    vh = hdeg == 0 ? LS.APoly() : LS.generic!(M, LS.monomials(Wh, 1:hdeg), "vh")[1]
    Lvb = LS.alie(vb, dyn)
    site_terms(i) = LS.aadd(LS.amul(gp, LS.Poly([i, i] => 1, [i] => -γ)),
                            LS.amul(λ1, LS.Poly([i, i] => 1, [EPS] => -2)),
                            LS.amul(λ2, LS.Poly([i] => 1, [MU] => -1)))
    rb = LS.aadd(LS.avar(LS.constp(1), c), site_terms(0), LS.ascale(Lvb, -1), j, LS.ascale(LS.ashift(j, 1), -1))
    h0, h1 = H
    obs = observable == :x0sq ? LS.Poly([0, 0] => -1) : error("observable")
    Rh = LS.aadd(LS.avar(LS.constp(1), Uh), LS.aconst(obs), LS.ascale(LS.alie(vh, dyn), -1),
                 LS.ashift(j, h0), LS.ascale(LS.ashift(j, h1 + 1), -1))
    for i in h0:h1
        LS.aadd!(Rh, site_terms(i))
        LS.aadd!(Rh, LS.ashift(Lvb, i), -1)
    end
    locs = [LS.Localiser(LS.Poly([EPS] => 1), 1), LS.Localiser(LS.Poly([EPS] => 2, [MU, MU] => -1), 1)]
    P = LS.SOSProblem(M)
    LS.addsos!(P, "bulk", rb; locs, weight = sensor_weight)
    hlocs = copy(locs)
    if cap   # ε = Σ_all y²/(2n) ≥ Σ_head y²/(2n): the only n-dependent datum besides the objective
        hs = filter(LS.issite, LS.avars(Rh))
        push!(hlocs, LS.Localiser(LS.padd(LS.Poly([EPS] => 2n), LS.Poly([[k, k] => -1 for k in hs]...)), capdeg))
    end
    LS.addsos!(P, "head", Rh; locs = hlocs, weight = sensor_weight)
    nH = h1 - h0 + 1
    P.obj[Uh] = 1; P.obj[c] = Q(n - nH)
    (; P, Uh, c, vb, j, vh, gp, rb, Rh, H, nH, n, F, dyn, scale = dyn.scale)
end

"""
    flux_sensor_cert(phi; w, vdeg, gdeg = 2, λdeg = 2gdeg − 2)

Spatial flux certificate with the global sensors ε = E/n, μ = Σy/n:
V = n g(ε) + n⁻¹ Σ_i S^i v ... (normalised per site: V/n = g(ε) + n⁻¹Σ S^i v). Window residual
  r = U − φ + g'(ε)(y_0² − γ y_0) + λ1(ε,μ)(y_0² − 2ε) + λ2(ε,μ)(y_0 − μ) − L_f v + j − S j
SOS on {ε ≥ 0, 2ε − μ² ≥ 0}. Summation over the ring kills j − Sj and both multiplier sums, leaving
n(U − Φ − L_f(V/n)) with V/n = g(E/n) + n⁻¹ Σ S^i v — one bounded problem for every n.
"""
function flux_sensor_cert(phi::LS.Poly; w, vdeg, gdeg = 2, F = 8, scaled = true, λdeg = 2 * gdeg - 2,
                          jdeg = vdeg + 1, hw = 0)
    dyn = LS.l96dyn(F; scaled); γ = dyn.γ
    M = LS.DModel()
    U = LS.newvar!(M, "U")
    gp = LS.APoly()
    for k in 1:gdeg
        z = LS.newvar!(M, "g$k")
        LS.aadd!(gp, LS.avar(LS.Poly(fill(EPS, k - 1) => k), z))
    end
    sens = [EPS, MU]
    # optional general mean-field part n·h(ε, μ) (weighted degree ≤ hw, terms containing μ only; the
    # pure-ε part is g): contributes per site h_ε (−y² + γy)·(−1) ... handled as below
    hε, hμ = LS.APoly(), LS.APoly()
    if hw > 0
        hmon = filter(m -> MU in m, LS.wmonomials(sens, hw, sensor_weight))
        h, _ = LS.generic!(M, hmon, "h")
        hε = LS.amap(p -> LS.pderiv(p, EPS), h); hμ = LS.amap(p -> LS.pderiv(p, MU), h)
    end
    λ1 = LS.generic!(M, LS.wmonomials(sens, λdeg, sensor_weight), "λ1")[1]
    λ2 = LS.generic!(M, LS.wmonomials(sens, λdeg + 1, sensor_weight), "λ2")[1]
    v = vdeg == 0 ? LS.APoly() : LS.generic!(M, LS.monomials(sites(0, w - 1), 1:vdeg), "v")[1]
    j = LS.generic!(M, LS.monomials(sites(-2, w - 1), 1:jdeg), "j")[1]
    r = LS.aadd(LS.avar(LS.constp(1), U), LS.aconst(LS.pscale(phi, -1)),
                LS.amul(gp, LS.Poly([0, 0] => 1, [0] => -γ)),
                LS.amul(λ1, LS.Poly([0, 0] => 1, [EPS] => -2)), LS.amul(λ2, LS.Poly([0] => 1, [MU] => -1)),
                LS.ascale(LS.alie(v, dyn), -1), j, LS.ascale(LS.ashift(j, 1), -1))
    # −L_f[n h] per site: h_ε (y_0² − γ y_0) − h_μ f_0(y)
    hw > 0 && LS.aadd!(r, LS.aadd(LS.amul(hε, LS.Poly([0, 0] => 1, [0] => -γ)), LS.ascale(LS.amul(hμ, LS.l96f(0, dyn)), -1)))
    locs = [LS.Localiser(LS.Poly([EPS] => 1), 1), LS.Localiser(LS.Poly([EPS] => 2, [MU, MU] => -1), 1)]
    P = LS.SOSProblem(M)
    LS.addsos!(P, "window", r; locs, weight = sensor_weight)
    P.obj[U] = 1
    (; P, U, v, j, r, gp, w, vdeg, F, phi, dyn, scale = dyn.scale)
end

# =========================================================================================
# 5. Mean-field sensors: translation-invariant quadratic correlation sums
# =========================================================================================
# Sensors: ε = (1/n)Σ y_i²/2, μ = (1/n)Σ y_i, C_a = (1/n)Σ y_i y_{i+a} (a = 1..A). Local densities
# d_ε = y_0²/2, d_μ = y_0, d_a = y_0 y_a. V = n·h(sensors) + Σ_i S^i v. Since L_f(n·s) = Σ_i S^i L_f d_s,
#   −L_f(n h) = −Σ_i Σ_s h_s(sensors) S^i L_f d_s        (local, with global coefficients),
# and the identities Σ_i (S^i d_s − s) = 0 admit multipliers λ_s(sensors). Window residual
#   r = U − φ − Σ_s h_s L_f d_s + Σ_s λ_s (d_s − s) − L_f v + j − S j
# must be ≥ 0 on a semialgebraic superset of the sensor image: ε ≥ 0, 2ε − μ² ≥ 0, 2ε ± C_a ≥ 0.
const CBASE = 1_000_000_100
csens(a) = CBASE + a
mf_weight(k) = (k == EPS || (k > CBASE && k <= CBASE + 50)) ? 2 : 1
function mf_sensors(A)
    S = [EPS, MU, (csens(a) for a in 1:A)...]
    dens = Dict(EPS => LS.Poly([0, 0] => 1 // 2), MU => LS.Poly([0] => 1))
    for a in 1:A; dens[csens(a)] = LS.Poly(sort([0, a]) => 1); end
    S, dens
end
function mf_locs(A)
    L = [LS.Localiser(LS.Poly([EPS] => 1), 1), LS.Localiser(LS.Poly([EPS] => 2, [MU, MU] => -1), 1)]
    for a in 1:A, sg in (1, -1)
        push!(L, LS.Localiser(LS.Poly([EPS] => 2, [csens(a)] => sg), 1))
    end
    L
end
"Add n·h(sensors) Lie terms and multiplier terms for one site i to APoly R."
function mf_site_terms!(R, hgrad, λ, dens, dyn, i)
    for (s, hs) in hgrad
        LS.aadd!(R, LS.amul(hs, LS.shiftp(LS.lie(dens[s], dyn), i)), -1)
    end
    for (s, λs) in λ
        LS.aadd!(R, LS.amul(λs, LS.padd(LS.shiftp(dens[s], i), LS.Poly([s] => -1))))
    end
    R
end
function mf_parts!(M, A, hw, λw)
    S, dens = mf_sensors(A)
    h, _ = LS.generic!(M, filter(!isempty, LS.wmonomials(S, hw, mf_weight)), "h")
    hgrad = Dict(s => LS.amap(p -> LS.pderiv(p, s), h) for s in S)
    λ = Dict(s => LS.generic!(M, LS.wmonomials(S, λw - mf_weight(s), mf_weight), "λ$s")[1] for s in S)
    S, dens, h, hgrad, λ
end

"""
    flux_mf_cert(phi; w, vdeg, A = 2, hw = 3, λw = 4)

Spatial flux certificate with mean-field sensors (see above). One bounded SDP valid for every n ≥ 4.
"""
function flux_mf_cert(phi::LS.Poly; w, vdeg, A = 2, hw = 3, λw = 4, F = 8, scaled = true, jdeg = max(vdeg + 1, 3),
                      jsens = false)
    dyn = LS.l96dyn(F; scaled)
    M = LS.DModel()
    U = LS.newvar!(M, "U")
    S, dens, h, hgrad, λ = mf_parts!(M, A, hw, λw)
    v = vdeg == 0 ? LS.APoly() : LS.generic!(M, LS.monomials(sites(0, w - 1), 1:vdeg), "v")[1]
    js = sites(-2, max(w, A + 1) - 1)
    # the flux is never differentiated, so it may carry global sensor coefficients (jsens = true)
    jmon = jsens ? filter(m -> any(LS.issite, m), LS.wmonomials(vcat(js, S), jdeg, mf_weight)) : LS.monomials(js, 1:jdeg)
    j = LS.generic!(M, jmon, "j")[1]
    r = LS.aadd(LS.avar(LS.constp(1), U), LS.aconst(LS.pscale(phi, -1)), LS.ascale(LS.alie(v, dyn), -1),
                j, LS.ascale(LS.ashift(j, 1), -1))
    mf_site_terms!(r, hgrad, λ, dens, dyn, 0)
    P = LS.SOSProblem(M)
    LS.addsos!(P, "window", r; locs = mf_locs(A), weight = mf_weight)
    P.obj[U] = 1
    (; P, U, v, j, r, h, A, w, vdeg, F, phi, dyn, scale = dyn.scale)
end
