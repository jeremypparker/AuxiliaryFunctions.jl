# Replay of local certificates on explicit rings, using the problem-format Lie derivative of
# examples/problems/common.jl (independent of the lattice Lie derivative in LocalSOS).
#
# Site k of the lattice is ring variable mod(k, n) + 1. Aliasing (k ↦ k mod n) is a polynomial
# substitution, so it preserves SOS, and L_f commutes with it by the chain rule; hence every window
# identity transfers to every ring length n ≥ 4. The functions below check that claim explicitly.

(@isdefined(PROBLEM_FORMAT) && @isdefined(lorenz96)) || include(joinpath(@__DIR__, "..", "..", "examples", "problems", "lorenz96.jl"))
isdefined(@__MODULE__, :LS) || include(joinpath(@__DIR__, "models.jl"))
using Random

ringsite(k, n) = mod(k, n) + 1
"LS.Poly (lattice labels) → problem-format Poly on the ring (sensor labels must be gone)."
function to_ring(p::LS.Poly, n)
    all(m -> all(LS.issite, m), keys(p)) || error("non-site label")
    canon([sort!([ringsite(k, n) for k in m]) => c for (m, c) in p])
end
"Problem-format Poly → LS.Poly (labels kept as ring indices)."
from_ring(p) = (d = LS.Poly(); for (m, c) in p; LS.addterm!(d, collect(Int, m), LS.Q(c)); end; d)

"Ring dynamics in the problem format: scaled (ẏ = F(y_{i+1}−y_{i−2})y_{i−1} − y_i + 1) or the package's own."
function ring_dyn(n; F = 8, scaled = true)
    scaled || return lorenz96(; n, degree = 2, F).dynamics
    L = [(i, i, -1) for i in 1:n]
    B = Tuple{Int,Int,Int,Int}[]
    for i in 1:n
        ip, im1, im2 = mod1(i + 1, n), mod1(i - 1, n), mod1(i - 2, n)
        push!(B, (i, min(ip, im1), max(ip, im1), F)); push!(B, (i, min(im2, im1), max(im2, im1), -F))
    end
    canon_quadratic((form = :quadratic, n = n, c = fill(1, n), L = L, B = B))
end

"Σ_{i=0}^{n-1} S^i p aliased onto the ring (problem format)."
function ring_sum(p::LS.Poly, n)
    out = Pair{Vector{Int},Any}[]
    for i in 0:n-1, (m, c) in p
        push!(out, sort!([ringsite(k + i, n) for k in m]) => c)
    end
    canon(out)
end

"""
Exact ring replay of a flux certificate at ring length n:
    n·U − Σ_i S^i φ − L_f(Σ_i S^i v) == Σ_i S^i r      (r = U − φ − L_f v + j − Sj, the window SOS)
with L_f from examples/problems/common.jl. Returns true/false.
"""
function replay_flux_ring(fc, z, n; F = fc.F)
    v = LS.aeval(fc.v, z); r = LS.aeval(fc.r, z); U = z[fc.U]
    dyn = ring_dyn(n; F, scaled = fc.dyn.β != 1)
    V = ring_sum(v, n)
    lhs = padd(constpoly(n * U), pscale(ring_sum(fc.phi, n), -1), pscale(lie(V, dyn), -1))
    iszeropoly(psub(lhs, ring_sum(r, n)))
end

# ---- big rings: exact evaluation at random integer points, L_f via a dual number -------------
struct D2; a::LS.Q; b::LS.Q; end
Base.:+(x::D2, y::D2) = D2(x.a + y.a, x.b + y.b)
Base.:*(x::D2, y::D2) = D2(x.a * y.a, x.a * y.b + x.b * y.a)
Base.:*(c::LS.Q, y::D2) = D2(c * y.a, c * y.b)
Base.zero(::Type{D2}) = D2(zero(LS.Q), zero(LS.Q))

"Exact f(y) for the scaled ring."
ring_f(y, n, F) = [F * (y[mod1(i + 1, n)] - y[mod1(i - 2, n)]) * y[mod1(i - 1, n)] - y[i] + 1 for i in 1:n]
function eval_windows(p::LS.Poly, n, x::Vector{T}) where {T}
    s = zero(T)
    for i in 0:n-1, (m, c) in p
        t = D2 === T ? D2(c, zero(LS.Q)) : c
        for k in m; t = t * x[ringsite(k + i, n)]; end
        s = s + t
    end
    s
end
"""
Probabilistic exact identity test (Schwartz–Zippel) at `npts` random integer points y ∈ [−R, R]^n:
evaluates n·U − Σφ(S^i y) − d/dt Σ v(S^i(y + t f(y)))|_{t=0} and Σ r(S^i y) in exact rationals.
Cost O(n · (|v| + |r|)) per point. Returns the maximum |difference| (must be 0).
"""
function replay_flux_points(fc, z, n; F = fc.F, npts = 2, R = 50, rng = MersenneTwister(1))
    fc.dyn.β == 1 && error("scaled certificates only")
    v = LS.aeval(fc.v, z); r = LS.aeval(fc.r, z); U = z[fc.U]
    worst = zero(LS.Q)
    for _ in 1:npts
        y = LS.Q.(rand(rng, -R:R, n))
        f = ring_f(y, n, LS.Q(F))
        yd = [D2(y[i], f[i]) for i in 1:n]
        Lv = eval_windows(v, n, yd).b
        lhs = n * U - eval_windows(fc.phi, n, y) - Lv
        rhs = eval_windows(r, n, y)
        worst = max(worst, abs(lhs - rhs))
    end
    worst
end

# ---- the package's own exact Lie kernel (src/core/dynamics.jl), for cross-checks ----------------
import AuxiliaryFunctions
const AFX = AuxiliaryFunctions
"Lie derivative of a problem-format polynomial by AuxiliaryFunctions' compiled exact QuadKernel."
function pkg_lie(p, dyn)
    d = AFX.QuadraticDynamics(dyn.c, dyn.L, dyn.B; n = dyn.n)
    K = AFX.to_kernel(d, AFX.QQ, AFX.KMono)
    q = AFX.lie(K, AFX.polynomial([(c, m) for (m, c) in p]).p)
    canon([sort!(collect(Int, AFX.indices(m))) => c for (m, c) in q.terms])
end

"""
Exact ring replay of a bulk+head defect certificate (defect_bulk_head) at ring length n:
    U − x_1² − L_f(Σ_i S^i v_b + v_h) == Σ_{i∉H} S^i r_b + R_h,   U = U_h + c (n − |H|).
"""
function replay_defect_ring(m, z, n)
    vb = LS.aeval(m.vb, z); vh = LS.aeval(m.vh, z); rb = LS.aeval(m.rb, z); Rh = LS.aeval(m.Rh, z)
    U = z[m.Uh] + z[m.c] * (n - m.nH)
    V = padd(ring_sum(vb, n), to_ring(vh, n))
    lhs = padd(constpoly(U), [[1, 1] => -1], pscale(lie(V, ring_dyn(n; F = m.F, scaled = m.dyn.β != 1)), -1))
    acc = Pair{Vector{Int},Any}[]
    for i in m.H[2]+1:m.H[1]+n-1, (mono, c) in rb
        push!(acc, sort!([ringsite(k + i, n) for k in mono]) => c)
    end
    iszeropoly(psub(lhs, padd(canon(acc), to_ring(Rh, n))))
end
