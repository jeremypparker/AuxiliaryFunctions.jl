@isdefined(KolmoQuadratic) || include("KolmoQuadratic.jl")
@isdefined(KolmoFourier) || include("KolmoFourier.jl")
using .KolmoQuadratic, .KolmoFourier, Printf
const Q = Rational{BigInt}
const KF = KolmoFourier

function obstruction(K, proposal)
    w = joint_witness(K, proposal)
    N = max(K+1, maximum(abs, keys(w.v)))
    M = FourierBox(1,N)
    b = balances(M)
    G = M.index[(0,4)]
    # Signed coefficients are real after a streamwise quarter-period shift.
    # Each state has a chain scale sqrt(B) and a shear at (0,K+1)
    # of magnitude sqrt(lambda * extra / 2). Evaluate exactly in the two radicals.
    state = Dict{Int,Tuple{Q,Int,Int}}(
        i => (Q(0),0,0) for i in keys(M.modes))
    for (j,a) in w.alpha, s in (-1,1)
        state[M.index[(0,s*j)]] = (-j*a/2,0,0)
    end
    for (y,a) in w.v, s in (-1,1)
        state[M.index[(s,s*y)]] = ((1+y*y)*a,1,0)
    end
    for s in (-1,1)
        state[M.index[(0,s*(K+1))]] = (Q(1),0,1)
    end
    function mass_polynomial(p)
        sums = Dict{Tuple{Int,Int},Q}()
        for (m,c) in p
            for i in m
                c *= state[i][1]
            end
            iszero(c) && continue
            nx = sum((state[i][2] for i in m); init=0)
            ny = sum((state[i][3] for i in m); init=0)
            if w.extra == 0 && ny > 0
                continue
            end
            @assert iseven(nx) && iseven(ny)
            KF.add!(sums,(nx÷2,ny÷2),c)
        end
        return sums
    end
    x, y = w.B/2, w.lm*w.extra/2
    at_atom(p) = sum((c*x^i*y^j for ((i,j),c) in p);init=Q(0))
    evaluate(p) = at_atom(mass_polynomial(p))
    r = KF.Poly((G,) => Q(1,2), (-G,) => Q(1,2))
    polynomials = [mul(b.E,b.E),mul(b.E,b.Z),mul(b.Z,b.Z),mul(b.E,r)]
    tests_p = map(p -> mass_polynomial(KF.derivative(M,p)),polynomials)
    tests = map(at_atom,tests_p)
    # Permit arbitrary mixed second moments of the two nonnegative masses
    # with the quadratic witness's first moments and fixed shears.
    moments = ((2,0),(1,1),(0,2))
    A = Q[get(p,m,Q(0)) for p in tests_p, m in moments]
    rhs = Q[-sum((c*x^i*y^j for ((i,j),c) in p if i+j <= 1);init=Q(0)) for p in tests_p]
    @assert all(i+j <= 2 for p in tests_p for (i,j) in keys(p))
    # Contradiction already follows from the first, second and fourth tests.
    rows = [1,2,4]
    trial = A[rows,:] \ rhs[rows]
    extension_gap = (A*trial-rhs)[3]
    return (; tests, E=evaluate(b.E), Z=evaluate(b.Z), LE=evaluate(b.LE),
            LZ=evaluate(b.LZ), r=evaluate(r), Lr=evaluate(KF.derivative(M,r)),
            I=w.I, extra=w.extra, B=w.B, chain=w.v, extension_gap, moments=trial)
end

if abspath(PROGRAM_FILE) == @__FILE__
    path = joinpath(@__DIR__,"..","..","..","..","agent_reports","scripts","astra_joint_tail","solutions.json")
    r = obstruction(12,load_solutions(path)[12]["joint"])
    for (key,v) in pairs(r)
        if v isa Real
            @printf "%s %.15g, exact sign %d\n" key Float64(v) sign(v)
        elseif key == :tests
            @show Float64.(v) sign.(v)
        elseif key == :chain
            @show sort!([y=>Float64((1+y*y)*a) for (y,a) in v];by=first)
        end
    end
end
