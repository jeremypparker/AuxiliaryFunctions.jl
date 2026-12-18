module KolmoLifted

using LinearAlgebra
using ..KolmoQuadratic: Q, ν, exact_decimal, freqs, chain_rows, positive_definite!

export anchor, perturbation, verify, default_anchor, certificates

"""
Quadratic lower residual minus a multiple of squared distance from a Fourier
reference. The free complex amplitude of the reference is the actual (1,0)
coefficient. All other reference coefficients are fixed shears or multiples
of this amplitude.
"""
function anchor(K, a::Q, w::Dict{Int,Q}, rho::Q)
    K >= 4 && Set(keys(w)) == Set(freqs(K)) && rho > 0 || error("invalid anchor")
    d = 2ν*(1+a)
    C = sum(j*abs(c)/2 for (j,c) in w)
    diagonal(l,out) = d - (out ? 2C/l : 0)
    diagonal((K+1)^2,true) > rho || error("exterior diagonal")
    r = Dict((0,j) => (ν*j*j*c - a*(j==4))/(2j*d) for (j,c) in w)
    base = -w[4]/2 - d*sum(abs2,values(r))
    d > rho || error("shear diagonal")

    slopes = Dict{Tuple{Int,Int},Q}()
    for i in 1:K, residue in 0:3
        lo, hi = chain_rows(K,residue,true)
        ys = [lo;hi]
        n = length(ys)
        A = zeros(Q,n,n)
        for j in 1:n
            y = ys[j]; λ = i*i+y*y
            A[j,j] = diagonal(λ,j>length(lo))
            for k in 1:min(j-1,length(lo))
                b = ys[k]; s = abs(y-b)
                A[j,k] = A[k,j] = get(w,s,Q(0))*s*i*(y+b)/(2λ*(i*i+b*b))
            end
        end
        if i == 1 && residue == 0
            j = findfirst(==(0),ys)
            others = setdiff(1:n,[j])
            v = zeros(Q,n)
            v[j] = 1
            v[others] = -(A[others,others] \ A[others,j])
            den = big(10)^10
            v = [round(BigInt,x*den)//den for x in v]
            for (y,t) in zip(ys,v)
                slopes[(1,y)] = t
            end
            # Sum of outer products of the coordinate departure maps.
            for k in others
                u = zeros(Q,n)
                u[k] = 1; u[j] = -v[k]
                A .-= rho .* (u*u')
            end
        else
            for j in 1:n
                A[j,j] -= rho
            end
        end
        positive_definite!(A) || error("anchor block ($i,$residue)")
    end
    return (; K, a, w, rho, r, slopes, base)
end

function default_anchor(; rho = Q(3,100))
    a = exact_decimal("0.056410")
    w = Dict(4 => exact_decimal("-0.105767920"), 12 => exact_decimal("-0.0000653456"))
    anchor(12,a,w,rho)
end

const Wave = Tuple{Int,Int}
opposite(k) = (-k[1],-k[2])
difference(k,p) = (k[1]-p[1],k[2]-p[2])
λ(k) = k[1]^2+k[2]^2
interaction(p,q) = -(p[1]*q[2]-p[2]*q[1])*(Q(1,λ(p))-Q(1,λ(q)))

function sqrthi(x)
    d = big(10)^8
    (isqrt(floor(BigInt,x*d*d))+1)//d
end

"""
Reference field in an arbitrary square truncation zero-extended to all modes.
Taking the reference phase real gives the two coefficients of interest:
F_(1,0) = gamma*b and Re F_(0,4) = f0 + f2*abs2(b).
The cross-term norm constants split the reference into shear and chain.
"""
function reference(A)
    s = Dict{Wave,Q}(p => a for (k,a) in A.r for p in (k,opposite(k)))
    t = Dict{Wave,Q}(p => a for (k,a) in A.slopes for p in (k,opposite(k)))
    at10, at4 = (1,0), (0,4)
    function bilinear(k, p, q)
        sum((interaction(j,difference(k,j))*a*get(q,difference(k,j),Q(0))
             for (j,a) in p if j != k); init=Q(0))
    end
    r = A.r[at4]
    gamma = -ν + bilinear(at10,s,t)
    f0 = -2-16ν*r
    f2 = bilinear(at4,t,t)/2
    function crossnorm(k, p)
        # Signed coordinates have squared norm twice the half-plane norm.
        sqrthi(2sum((abs2(interaction(j,difference(k,j))*a)
                    for (j,a) in p if j != k); init=Q(0)))
    end
    h10, g10 = crossnorm(at10,s), crossnorm(at10,t)
    h4, g4 = crossnorm(at4,s)+16ν, crossnorm(at4,t)
    r2 = sum(abs2,values(A.r))
    t2 = sum(abs2,values(A.slopes))
    er = sum(abs2(a)/λ(k) for (k,a) in A.r)
    et = sum(abs2(a)/λ(k) for (k,a) in A.slopes)
    I = -r/4
    return (; r, gamma, f0, f2, h10, g10, h4, g4, r2, t2, er, et, I)
end

"""
V = V_base + eps*(-kappa*E + c*E^2 + d*E*Z + g*Z^2
                   + (1 + eta*(Re(a_04)-r))*abs2(a_10)).
The totals are kept scalar. All remaining shell interactions are quadratic
in the departure from the reference, with uniform convolution bounds.
"""
function perturbation(A; kappa=Q(1,5), eta=Q(-1,200), c=Q(1,100000),
                      d=Q(1,10000000), g=Q(1,100000000), sensor=Q(1),
                      reference_data=reference(A))
    min(kappa,d,g,sensor) >= 0 || error("sign of perturbation")
    R = reference_data
    η = abs(eta)
    rd = 8 + abs(R.r)
    8max(c,0)+61d <= kappa || error("energy derivative coefficient")
    upper = kappa+8max(-c,0)
    Δ = 2abs(c)+d
    # E <= 4, Z <= 61 and |b| <= 2 on the absorbing domain.
    rn, tn = sqrthi(R.r2), sqrthi(R.t2)
    a0, a2 = R.I-2ν*R.r2, 2ν*R.t2
    a0 > 0 || error("reference injection")
    zloss = 16*(4d+122g)
    u0, u2 = kappa-2c*R.er-d*R.r2, 2c*R.et+d*R.t2
    # P[s] lower bounds the reference contribution. D[s]*distance and
    # H*distance^2 bound all discarded mixed and exterior interactions.
    P = Q[u0*a0-zloss*R.I, 0, -u0*a2-u2*a0-2sensor*R.gamma-eta*R.f0, 0, u2*a2-eta*R.f2]
    D = Q[upper*(Q(1,4)+4ν*rn)+zloss/4+2rn*Δ*a0,
          4ν*upper*tn+2(sensor+η*rd)*R.h10+2tn*Δ*a0,
          2(sensor+η*rd)*R.g10+2η*abs(R.gamma)+η*R.h4+2rn*Δ*a2,
          η*R.g4+2tn*Δ*a2]
    H = 2ν*upper+4(sensor+η*rd)+16η+Δ*(a0+4a2)
    return (; P,D,H,R,kappa,eta,c,d,g,sensor)
end

function bernstein(p, lo, hi)
    n = length(p)-1
    power = [sum(p[j+1]*binomial(j,i)*lo^(j-i)*(hi-lo)^i for j in i:n) for i in 0:n]
    [sum(power[i+1]*Q(binomial(j,i),binomial(n,i)) for i in 0:j) for j in 0:n]
end

"""
Exact certificate on E <= 4, Z <= 61. Complete the distance square
and certify the resulting univariate polynomial on [0,2] with rational
Bernstein coefficients on a uniform partition.
"""
function verify(A, P; eps::Q, bound::Q, cells=16)
    eps > 0 && cells > 0 || return (; ok=false, margin=nothing)
    ρ = A.rho-eps*P.H
    ρ > 0 || return (; ok=false, margin=nothing)
    v = zeros(Q, max(length(P.P),2length(P.D)-1))
    v[1:length(P.P)] .= 4ρ*eps .* P.P
    v[1] += 4ρ*(A.base-bound)
    for i in eachindex(P.D), j in eachindex(P.D)
        v[i+j-1] -= eps^2*P.D[i]*P.D[j]
    end
    margin = minimum(minimum(bernstein(v,Q(2j,cells),Q(2(j+1),cells))) for j in 0:cells-1)
    return (; ok=margin>=0, margin)
end

"Solver-free replay of the three frozen uniform certificates."
function certificates()
    A = default_anchor()
    out = Dict()
    for (kind, eps, κ, η, c, d, g, bound) in (
        (:quadratic, Q(51,10000), Q(13,40), Q(0), Q(0), Q(0), Q(0), Q(626659,12500000)),
        (:cubic, Q(1,200), Q(3,8), Q(-1,2000), Q(0), Q(0), Q(0), Q(5013977,100000000)),
        (:quartic, Q(1,200), Q(3,8), Q(-1,2000), Q(3,6400), Q(1,10000000), Q(1,100000000), Q(50139709,1000000000)),
    )
        P = perturbation(A;kappa=κ,eta=η,c,d,g)
        result = verify(A,P;eps,bound,cells=64)
        out[kind] = (; bound, eps, parameters=P, result)
    end
    return out
end

end
