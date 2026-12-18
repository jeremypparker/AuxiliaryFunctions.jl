include("KolmoQuadratic.jl")
include("KolmoLifted.jl")
using .KolmoLifted, Printf
const Q = Rational{BigInt}

function scan(A, kind)
    R = KolmoLifted.reference(A)
    points = range(0,2;length=101)
    best = (; lower=-Inf)
    for k in 1:32, h in (kind == :quadratic ? (0,) : -30:10),
        cfrac in (kind == :quartic ? (Q(-1),Q(-1,4),Q(-1,100),Q(1,100),Q(1,4),Q(1,2),Q(3,4),Q(99,100)) : (Q(0),))
        kappa, eta = Q(k,40), Q(h,2000)
        c = cfrac*kappa/8
        d,g = kind == :quartic ? (Q(1,10000000),Q(1,100000000)) : (Q(0),Q(0))
        P = perturbation(A;kappa,eta,c,d,g,reference_data=R)
        p = [evalpoly(s,Float64.(P.P)) for s in points]
        u = [evalpoly(s,Float64.(P.D))^2 for s in points]
        for i in 1:80
            eps = Q(i,10000)
            rho = Float64(A.rho-eps*P.H)
            rho > 0 || break
            e = Float64(eps)
            approximate = Float64(A.base)+minimum(p.*e .- (e^2/(4rho)).*u)
            approximate > best.lower || continue
            # Search uses floating point. Only the exact replay certifies a result.
            best = (; lower=approximate, eps, kappa, eta, c, d, g)
        end
    end
    (;eps,kappa,eta,c,d,g) = best
    P = perturbation(A;kappa,eta,c,d,g)
    for digits in (9,8,7,6)
        den = big(10)^digits
        bound = floor(BigInt,best.lower*den)//den
        r = verify(A,P;eps,bound,cells=64)
        r.ok && return (;best...,bound,margin=r.margin)
    end
    error("numerical search result failed verification")
end

A = default_anchor()
println("anchor = ",Float64(A.base)," rho = ",Float64(A.rho))
for kind in (:quadratic,:cubic,:quartic)
    r = scan(A,kind)
    println(kind," ",merge(r,(;margin=Float64(r.margin))))
    flush(stdout)
end
