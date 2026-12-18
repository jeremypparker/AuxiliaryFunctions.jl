# Computer-assisted proof (interval arithmetic) of a positive Lyapunov exponent on an
# explicit periodic orbit of the 3-dof Hamiltonian benchmark P8.
#
# RUN (self-contained; only dependency is IntervalArithmetic.jl, v1.0.x):
#     julia --project=examples/auxfn/validated_env -e 'using Pkg; Pkg.instantiate()'
#     julia --project=examples/auxfn/validated_env examples/auxfn/axial_orbit_validated.jl
# Runtime ~ 6 s including compilation (Julia 1.13, IntervalArithmetic 1.0.15).  Every `@assert` below is a proof step;
# the script prints "ALL CHECKS PASSED" only if all of them hold.
#
# System P8: x = (q1,q2,q3,p1,p2,p3),  H = |p|^2/2 + V(q),  energy E = 3,
#   V = q1^2/2 + 3/5 q2^2 + 7/10 q3^2 + q1^2 q2^2 + 3/4 q2^2 q3^2 + 5/4 q1^2 q3^2
#       + 1/20 (q1^4+q2^4+q3^4) + 1/5 q1^2 q2 + 1/4 q1 q3^2 + 1/5 q1 q2 q3.
# The plane q1=q3=p1=p3=0 is invariant; on it s=q2 obeys s'' = -(6/5)s - s^3/5.
# Orbit: s(0)=0, s'(0)=sqrt(6)  (so H = 3).  Transverse variational equation
#   u'' = -M(s) u,  u = (dq1,dq3),  M = [1+2s^2+2s/5   s/5 ; s/5   7/5+3s^2/2],
# and the linearisation is block-diagonal (in-plane block | transverse block) along the
# plane because d2V/dq1dq2 = d2V/dq2dq3 = 0 there.  All of this is PROVED in step 0 by
# exact rational arithmetic (Richardson-exact finite differences of the quartic V).
#
# Method.
#  1. Interval Taylor-series integration (order N=24, fixed step h=1/20) of the 18-dim
#     system (s, s', 4x4 transverse fundamental matrix Phi in coordinates (u1,u3,u1',u3')).
#     Each step: a priori enclosure B verified by the Picard condition
#     y0 + [0,h] f(B) ⊂ int(B); Lagrange remainder = N-th Taylor coefficient over B times
#     [0,h]^N.  All arithmetic is IntervalArithmetic.jl (directed rounding).
#  2. Return time: on the last step the Taylor model of s is evaluated at thin times; a
#     strict sign change of s (from <0 to >0) with s'>0 on the bracket proves a T in the
#     bracket with s(T)=0, s'(T)>0, hence s'(T)=sqrt(6) by exact energy conservation, so T
#     is a period (minimality is irrelevant for the exponent).  Phi(T) is enclosed by
#     evaluating the Taylor model on the whole interval [T].
#  3. Phi(T) is symplectic (u''=-M u, M symmetric), so its characteristic polynomial is
#     mu^4 - a mu^3 + b mu^2 - a mu + 1 with a = tr Phi, b = sum of principal 2x2 minors.
#     With nu = mu + 1/mu: nu^2 - a nu + (b-2) = 0.  We prove both nu are real with
#     nu1 < -2 (real hyperbolic pair, mu_max < -1) and -2 < nu2 < 2 (elliptic pair on the
#     unit circle).  |mu_max| = (|nu1| + sqrt(nu1^2-4))/2; lambda_1(orbit) = log|mu_max|/T.
#     Cross-check: direct sign change of the (non-palindromised) interval char. poly.
#  Consequence: the periodic-orbit measure has Lyapunov spectrum
#     (+L, 0, 0, 0, 0, -L),  L = log|mu_max|/T  (in-plane pair: trivial multipliers 1,1;
#     elliptic pair: exponent 0), so  max_mu lambda_1 >= L  and  max_mu (lambda_1+lambda_2) >= L,
#     max_mu (lambda_1+lambda_2+lambda_3) >= L.
#
# Rigour caveats: the only non-interval inputs are exact integers/rationals; floating
# point is used only to choose bracket points (any choice is then verified).  Relies on
# the correctness of IntervalArithmetic.jl's rounding for +,-,*,/,sqrt,log.

using IntervalArithmetic
using Printf

const Iv = Interval{Float64}
iv(x) = interval(Float64, x)          # exact Int/Rational -> enclosing interval
const ZERO = iv(0)
const C6_5, C1_5, C2_5, C7_5, C3_2 = iv(6//5), iv(1//5), iv(2//5), iv(7//5), iv(3//2)

# ---------------------------------------------------------------- step 0: exact model check
function step0_model_check()
    V(q) = (q[1]^2 / 2 + 3 // 5 * q[2]^2 + 7 // 10 * q[3]^2 + q[1]^2 * q[2]^2 +
            3 // 4 * q[2]^2 * q[3]^2 + 5 // 4 * q[1]^2 * q[3]^2 +
            1 // 20 * (q[1]^4 + q[2]^4 + q[3]^4) + 1 // 5 * q[1]^2 * q[2] +
            1 // 4 * q[1] * q[3]^2 + 1 // 5 * q[1] * q[2] * q[3])
    e(i) = [i == k ? 1 // 1 : 0 // 1 for k in 1:3]
    # V is a polynomial of degree 4.  Central differences have error c2 h^2 + c4 h^4 with
    # c4 involving 5th/6th derivatives = 0, so Richardson (4D(h)-D(2h))/3 is EXACT.
    d1(q, i, h) = (V(q + h * e(i)) - V(q - h * e(i))) / (2h)
    d2(q, i, j, h) = (V(q + h * e(i) + h * e(j)) - V(q + h * e(i) - h * e(j)) -
                      V(q - h * e(i) + h * e(j)) + V(q - h * e(i) - h * e(j))) / (4h^2)
    R(f) = (4f(1 // 1) - f(2 // 1)) / 3
    M(s) = [1+2s^2+2s/5 0 s/5; 0 6//5+3s^2/5 0; s/5 0 7//5+3s^2/2]   # full Hessian on plane
    for s in (-3 // 1, -1 // 2, 0 // 1, 2 // 7, 5 // 3, 4 // 1)    # >= deg+1 points: identity in s
        q = [0 // 1, s, 0 // 1]
        @assert R(h -> d1(q, 1, h)) == 0 && R(h -> d1(q, 3, h)) == 0       # plane invariant
        @assert R(h -> d1(q, 2, h)) == 6 // 5 * s + s^3 / 5               # s'' = -(6/5)s - s^3/5
        for i in 1:3, j in 1:3
            @assert R(h -> d2(q, i, j, h)) == M(s)[i, j]
        end
    end
    # (the check of d2 with i==j uses the 2h-step diagonal stencil, still exact by the same argument)
    println("step 0: invariance, in-plane force and Hessian M(s) verified exactly (rational arithmetic)")
end

# ---------------------------------------------------------------- Taylor jets
# state: y[1]=s, y[2]=s', y[3:18] = Phi columns j=1..4, each (u1,u3,v1,v3)
const NS = 18
conv(a, b, k) = sum(a[j+1] * b[k-j+1] for j in 0:k)

function jet(y::Vector{Iv}, n::Int)
    c = [Iv[y[i]] for i in 1:NS]
    sq = Iv[]
    for k in 0:n-1
        push!(sq, conv(c[1], c[1], k))
        cube = conv(sq, c[1], k)
        push!(c[1], c[2][k+1] / (k + 1))
        push!(c[2], (-C6_5 * c[1][k+1] - C1_5 * cube) / (k + 1))
        for j in 0:3
            u1, u3, v1, v3 = c[3+4j], c[4+4j], c[5+4j], c[6+4j]
            su1 = conv(c[1], u1, k); su3 = conv(c[1], u3, k)
            m1 = u1[k+1] + 2 * conv(sq, u1, k) + C2_5 * su1 + C1_5 * su3
            m3 = C1_5 * su1 + C7_5 * u3[k+1] + C3_2 * conv(sq, u3, k)
            push!(u1, v1[k+1] / (k + 1)); push!(u3, v3[k+1] / (k + 1))
            push!(v1, -m1 / (k + 1)); push!(v3, -m3 / (k + 1))
        end
    end
    c
end

const N = 24
const H = iv(1 // 20)

# Returns (Taylor coefficients 0..N-1 at y, remainder coefficient valid on [0,h]).
function taylor_model(y::Vector{Iv}, h::Iv)
    hh = interval(0, sup(h))
    # candidate B = y + [0,h] f(y), inflated; any candidate is then verified (Picard test)
    B = copy(y)
    for _ in 1:30
        f = [ci[2] for ci in jet(B, 1)]
        P = [y[i] + hh * f[i] for i in 1:NS]
        if all(isinterior(P[i], B[i]) for i in 1:NS)
            rem = [ci[N+1] for ci in jet(B, N)]
            return jet(y, N - 1), rem
        end
        # next candidate: Picard image inflated by 10% (+ tiny absolute) -- only a heuristic
        B = [P[i] + interval(-1, 1) * (0.1 * diam(P[i]) + 1e-12 * (1 + mag(P[i]))) for i in 1:NS]
    end
    error("a priori enclosure failed")
end

evaltm(c, rem, τ) = [begin
    a = rem[i] * τ^N
    for k in N:-1:1
        a = a + c[i][k] * τ^(k - 1)
    end
    a
end for i in 1:NS]
# (plain powers of tau; rigorous, slightly wider than Horner)

function main()
    t0 = time()
    step0_model_check()

    y = fill(ZERO, NS)
    y[2] = sqrt(iv(6))
    for j in 0:3
        y[3+4j+j] = iv(1)               # Phi(0) = I in (u1,u3,v1,v3)
    end
    nsteps = 94                          # 94/20 = 4.70 < T ≈ 4.7334 < 4.75
    for _ in 1:nsteps
        c, rem = taylor_model(y, H)
        y = evaltm(c, rem, H)
    end
    tstart = nsteps * H
    @printf("after %d steps: width(s)=%.2e  max width(Phi)=%.2e\n", nsteps, diam(y[1]),
            maximum(diam.(y[3:end])))

    # ---------------- return time on the last step
    c, rem = taylor_model(y, H)
    sval(τ) = evaltm(c, rem, iv(τ))[1]
    # float-guided bisection for a tight bracket, every bracket end then verified
    lo, hi = 0.0, 0.05
    @assert sup(sval(lo)) < 0 && inf(sval(hi)) > 0
    for _ in 1:200
        m = (lo + hi) / 2
        v = sval(m)
        if sup(v) < 0
            lo = m
        elseif inf(v) > 0
            hi = m
        else
            break
        end
    end
    # widen into the zone where sign is certain
    a_ = lo; b_ = hi
    @assert sup(sval(a_)) < 0 && inf(sval(b_)) > 0             # strict sign change: IVT
    τI = interval(a_, b_)
    yT = evaltm(c, rem, τI)
    @assert inf(yT[2]) > 0                                      # s'(T) > 0 on whole bracket
    TI = tstart + τI
    @printf("period T ∈ [%.15f, %.15f]  (width %.1e)\n", inf(TI), sup(TI), diam(TI))
    @printf("  s'(T) ∈ [%.12f, %.12f], sqrt(6) = %.12f\n", inf(yT[2]), sup(yT[2]), sqrt(6))

    Φ = [yT[3+4(j-1)+(i-1)] for i in 1:4, j in 1:4]           # columns = solutions
    println("monodromy Phi(T) (midpoints; max radius = ",
            @sprintf("%.2e", maximum(radius.(Φ))), "):")
    for i in 1:4
        println("  ", join([@sprintf("%+.12f", mid(Φ[i, j])) for j in 1:4], "  "))
    end
    # sanity: symplectic  Phi' J Phi ∋ J, det ∋ 1
    J = [ZERO ZERO iv(1) ZERO; ZERO ZERO ZERO iv(1); iv(-1) ZERO ZERO ZERO; ZERO iv(-1) ZERO ZERO]
    S = permutedims(Φ) * J * Φ
    @assert all(in_interval(mid(J[i, j]), S[i, j]) for i in 1:4, j in 1:4)

    # ---------------- multipliers
    a = sum(Φ[i, i] for i in 1:4)
    b = sum(Φ[i, i] * Φ[j, j] - Φ[i, j] * Φ[j, i] for i in 1:4 for j in i+1:4)
    D = a^2 - 4 * (b - 2)
    @assert inf(D) > 0
    ν1 = (a - sqrt(D)) / 2
    ν2 = (a + sqrt(D)) / 2
    @assert sup(ν1) < -2                                        # real hyperbolic pair
    @assert inf(ν2) > -2 && sup(ν2) < 2                         # elliptic pair on |mu|=1
    absν1 = -ν1
    μmax = (absν1 + sqrt(absν1^2 - 4)) / 2                      # = |mu_max|, mu_max < -1
    μmin = (absν1 - sqrt(absν1^2 - 4)) / 2
    θ = acos(ν2 / 2)
    @printf("nu1 ∈ [%.12f, %.12f],  nu2 ∈ [%.12f, %.12f]\n", inf(ν1), sup(ν1), inf(ν2), sup(ν2))
    @printf("hyperbolic multipliers: -[%.12f, %.12f], -[%.12f, %.12f]\n",
            inf(μmax), sup(μmax), inf(μmin), sup(μmin))
    @printf("elliptic multipliers: exp(±iθ), θ ∈ [%.10f, %.10f]  (Re = nu2/2 ∈ [%.10f, %.10f])\n",
            inf(θ), sup(θ), inf(ν2) / 2, sup(ν2) / 2)

    # cross-check: direct char poly of Phi (general Faddeev–LeVerrier, not palindromised)
    Id = [i == j ? iv(1) : ZERO for i in 1:4, j in 1:4]
    Mk = copy(Id); cs = Iv[iv(1)]
    for k in 1:4
        AM = Φ * Mk
        ck = -sum(AM[i, i] for i in 1:4) / k
        push!(cs, ck)
        Mk = AM + ck * Id
    end
    p(μ) = ((((cs[1] * μ + cs[2]) * μ + cs[3]) * μ + cs[4]) * μ + cs[5])
    m1 = -sup(μmax) - 1e-6; m2 = -inf(μmax) + 1e-6   # bracket around -|mu_max| (cross-check only)
    pa = p(iv(m1)); pb = p(iv(m2))
    @assert (sup(pa) < 0 && inf(pb) > 0) || (inf(pa) > 0 && sup(pb) < 0)
    println("cross-check: char. poly. changes sign on [-|mu_max|-1e-6, -|mu_max|+1e-6] ✓")

    L = log(μmax) / TI
    @printf("\nRESULT: orbit exponent L = log|mu_max|/T ∈ [%.12f, %.12f]\n", inf(L), sup(L))
    @printf("  => sup over invariant measures of lambda_1, lambda_1+lambda_2, lambda_1+lambda_2+lambda_3 >= %.10f (rigorous)\n",
            inf(L))
    @assert inf(L) > 0.0774
    println("ALL CHECKS PASSED   (", round(time() - t0, digits = 1), " s incl. compilation)")
end

main()
