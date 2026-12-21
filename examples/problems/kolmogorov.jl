# P3: Galerkin Kolmogorov flow (2D vorticity), ported from
# agent_reports/scripts/julia_d1_prototype/galerkin.jl (same modes, same coefficients).
include(joinpath(@__DIR__, "common.jl"))

"""
Translation by a quarter period in direction `dir` (1 = x, 2 = y): a_k → i^{k_dir} a_k, a signed
permutation of z = [Re a; Im a] (multiplication by i maps (re, im) to (−im, re)). Together with
complex conjugation it generates a non-abelian (dihedral-type) group.
"""
function quarter_shift(half, dir, name)
    m = length(half); n = 2m
    perm = collect(1:n); sign = ones(Int, n)
    for (j, k) in enumerate(half)
        r = mod(k[dir], 4)
        if r == 1          # (re, im) ↦ (−im, re)
            perm[j] = j + m; sign[j] = -1; perm[j+m] = j; sign[j+m] = 1
        elseif r == 2
            sign[j] = -1; sign[j+m] = -1
        elseif r == 3      # (re, im) ↦ (im, −re)
            perm[j] = j + m; sign[j] = 1; perm[j+m] = j; sign[j+m] = -1
        end
    end
    return (name = name, perm = perm, sign = sign)
end

"""
    kolmogorov(; kx = 1, ky = 4, degree = 2, ν = 1//30, forcing = -2)

Vorticity Fourier–Galerkin truncation on the box |k_x| ≤ kx, |k_y| ≤ ky (ky ≥ 4) of a
2π-periodic domain, forcing at (0,4) with amplitude `forcing`, viscosity ν.
Coordinates z = [Re a; Im a] over the half-plane modes, n = 2·#modes.
Φ = dissipation = 2ν Σ z_i²; lower bound on its mean (`:lower`), quadratic V.
"""
function kolmogorov(; kx = 1, ky = 4, degree = 2, ν = 1 // 30, forcing = -2)
    ky >= 4 && kx >= 1 || error("need ky ≥ 4, kx ≥ 1")
    positive(k) = k > (0, 0)
    lam(k) = k[1]^2 + k[2]^2
    cross2(p, q) = p[1] * q[2] - p[2] * q[1]
    interaction(p, q) = -cross2(p, q) * (1 // lam(p) - 1 // lam(q))
    half = [(x, y) for x in 0:kx for y in -ky:ky if positive((x, y))]
    signed = vcat(half, [(-x, -y) for (x, y) in half])
    index = Dict(k => i for (i, k) in enumerate(half))
    retained(k) = k != (0, 0) && abs(k[1]) <= kx && abs(k[2]) <= ky
    m = length(half); n = 2m
    B = Tuple{Int,Int,Int,Rational{Int}}[]
    for (out, k) in enumerate(half), p in signed
        q = (k[1] - p[1], k[2] - p[2])
        (p < q && retained(q)) || continue
        c = interaction(p, q)
        iszero(c) && continue
        i = index[positive(p) ? p : (-p[1], -p[2])]
        j = index[positive(q) ? q : (-q[1], -q[2])]
        sp = positive(p) ? 1 : -1
        sq = positive(q) ? 1 : -1
        push!(B, (out, i, j, c), (out, i + m, j + m, -sp * sq * c))
        push!(B, (out + m, i, j + m, sq * c), (out + m, i + m, j, sp * c))
    end
    lamz = [lam.(half); lam.(half)]
    L = [(i, i, -ν * lamz[i]) for i in 1:n]
    c = zeros(Rational{Int}, n)
    c[index[(0, 4)]] = forcing
    dyn = canon_quadratic((form = :quadratic, n = n, c = c, L = L, B = B))
    Φ = sumsq(1:n; c = 2ν)
    Dlam = 2forcing^2 // (ν * 16^2)
    varnames = vcat(["re$(k)" for k in half], ["im$(k)" for k in half])
    syms = [
        (name = "complex conjugation (y→−y reflection composed with rotation)", perm = collect(1:n), sign = [ones(Int, m); -ones(Int, m)]),
        (name = "x-shift by π: a_k → (−1)^{k_x} a_k", perm = collect(1:n), sign = repeat([iseven(k[1]) ? 1 : -1 for k in half], 2)),
        (name = "y-shift by π: a_k → (−1)^{k_y} a_k", perm = collect(1:n), sign = repeat([iseven(k[2]) ? 1 : -1 for k in half], 2)),
        quarter_shift(half, 1, "x-shift by π/2: a_k → i^{k_x} a_k"),
        quarter_shift(half, 2, "y-shift by π/2: a_k → i^{k_y} a_k (the forcing has period π/2 in y)"),
    ]
    known = Dict((1, 4) => 0.10345870526, (4, 4) => 0.06705617216, (5, 5) => 0.0591600050)
    ref = Any[(value = Dlam, kind = :attained, source = "Laminar equilibrium a_(0,4) = F/(16ν), with dissipation 2F²/(ν·16²)")]
    degree == 2 && ν == 1 // 30 && forcing == -2 && haskey(known, (kx, ky)) &&
        push!(ref, (value = known[(kx, ky)], kind = :bound,
        source = "julia_d1_prototype dense.csv/dense_full.csv (quadratic V, MOSEK)"))
    make_problem(; name = "kolmogorov", kind = :time_average, params = (; kx, ky, degree, ν, forcing),
        n, varnames, dynamics = dyn, observable = Φ, direction = :lower,
        sets = (Ω = (ineq = [], eq = []),), degree,
        conserved = [(name = "enstrophy Σz²", poly = sumsq(1:n), by = :quadratic),
                     (name = "energy Σz²/λ", poly = canon([[i, i] => 1 // lamz[i] for i in 1:n]), by = :quadratic)],
        symmetries = syms, reference = ref, laminar_dissipation = Dlam, modes = half,
        notes = "Same model as galerkin.jl (ν=1/30, forcing −2 at k=(0,4), L_F=16). Continuous x-translations " *
                "(a_k → e^{ik_x s}a_k) and the y-reflection with phase e^{iπk_y/4} are symmetries too but are not signed " *
                "permutations, so not listed. The quadratic-V bound is still decreasing at (8,8).")
end
