# Exact replay with rational root enclosures. The SDP's Fourier roots and its
# solver tolerances do not enter the positivity test.
const C = Complex{Q}

function sqrt_bounds(lo, hi, den)
    scaled_floor(q) = fld(numerator(q) * den^2, denominator(q))
    Q(isqrt(scaled_floor(lo)),den), Q(isqrt(scaled_floor(hi))+1,den)
end

function enclosed_roots(n; bits = 64)
    den = big(2)^bits
    base = ispow2(n) ? 4 : 3
    iseven(n) && n % base == 0 && ispow2(n ÷ base) || error("root enclosure needs n = 2^j or 3*2^j")
    lo = hi = base == 4 ? Q(0) : Q(-1,2)
    for _ in 1:trailing_zeros(n ÷ base)
        lo, hi = sqrt_bounds((1+lo)/2, (1+hi)/2, den)
    end
    slo, shi = sqrt_bounds(1-hi^2, 1-lo^2, den)
    w = complex((hi+lo)/2, (shi+slo)/2)
    err = (hi-lo+shi-slo)/2
    powerr = n * err * (1+err)^n
    roundq(x) = Q(round(BigInt, x*den),den)
    roots = [complex(roundq(real(w^k)),roundq(imag(w^k))) for k in 0:fld(n,2)]
    roots[end] = -1
    append!(roots, conj.(reverse(roots[2:end-1])))
    roots, powerr + 1//den
end

roundc(z; bits=40) = complex(LS.ratq(real(z); bits),LS.ratq(imag(z); bits))
abs1(z) = abs(real(z)) + abs(imag(z))
function realify(G)
    A, B = real.(G), imag.(G)
    [A -B; B A]
end


function add_hermitian!(p, m, c, n)
    addterm!(p, m, c)
    mb = bar(m,n)
    m == mb || addterm!(p, mb, conj(c))
end

"Replay at exact U, using exact coefficient correction and a rational PSD perturbation budget."
function verify(sol, U)
    n, F = sol.n, sol.F
    roots, delta = enclosed_roots(n)
    D = field(n,F,roots,sol.defect ? (0:n-1) : sol.head)
    phi = observable(n,roots,sol.defect)
    E = energy_relation(n,C)
    T = Dict{Mono,C}(Int[] => Q(U)/F^2)
    for (m,c) in phi
        addterm!(T,m,-c)
    end
    v = Dict{Mono,C}()
    mu = Dict{Mono,C}()
    for (p,values) in ((v,sol.v),(mu,sol.mu))
        for (m,c) in values
            add_hermitian!(p, m, roundc(c), n)
        end
    end
    for (m,c) in v, (b,f) in lie(m,D)
        addterm!(T,b,-c*f)
    end
    for (m,c) in mu, (b,e) in E
        addterm!(T,sort!(vcat(m,b)),c*e)
    end
    # Bound each exact coefficient's error from replacing roots by rational centres.
    # Each derivative has at most n ordered products of two root coefficients (a difference).
    error = delta * (4 + 2F*n*sum(length(m)*abs1(c) for (m,c) in v))
    slots = Dict{Mono,Vector{Tuple{Int,Int,Int,Q,Int}}}()
    blocks = bases(n,sol.head,sol.defect)
    grams = [roundc.(G) for G in sol.matrices]
    for (block,(B,g,paired)) in enumerate(blocks)
        factor = paired ? Q(1) : Q(1,2)
        G = grams[block]
        for i in eachindex(B), j in i:length(B)
            m = sort!(vcat(bar(B[i],n),B[j],g))
            mb = bar(m,n)
            s = canonical(m,n) ? 1 : -1
            s == -1 && (m = mb)
            realrow = m == bar(m,n)
            coeff = i != j && realrow ? 4factor : 2factor
            s = realrow ? 0 : s
            push!(get!(slots,m,Tuple{Int,Int,Int,Q,Int}[]),(block,i,j,coeff,s))
            c = G[i,j]
            addterm!(T,m,-coeff*complex(real(c),s*imag(c)))
        end
    end
    # All potentially nonzero exact rows have a slot, including E times two tail modes.
    all(m -> !canonical(m,n) || haskey(slots,m), keys(T)) ||
        return (; ok = false, why = "coefficient outside Gram span")
    for (m, entries) in slots
        residual = get(T,m,zero(C))
        b,i,j,w,s = first(entries)
        iszero(imag(residual)) || s != 0 || return (; ok=false, why="imaginary self-conjugate row")
        grams[b][i,j] += complex(real(residual),s*imag(residual))/w
        grams[b][j,i] = conj(grams[b][i,j])
    end
    # Each selected entry serves one conjugate pair of rows, and |w| >= 1.
    # The exact remaining correction has complex magnitude <= error per entry.
    # We budget 2*d*error in the realified Gram using its maximum absolute row sum.
    tests = [size(G,1) <= 10 ? LS.exact_psd(realify(G) - (2size(G,1)*error)*I) :
             dense_psd(G,error) for G in grams]
    (; ok = all(first,tests), pivots = last.(tests), U = Q(U), error)
end

function dense_psd(G, error)
    # A floating Cholesky only proposes factors. The inequalities below use
    # exact integer products and rational row sums. This avoids fraction swell
    # in the dense defect Gram.
    chol = cholesky(Hermitian(ComplexF64.(G)); check=false)
    issuccess(chol) || return false, -Inf
    L = Matrix(chol.L)
    X = inv(LowerTriangular(L))
    den = big(2)^40
    roundnum(z) = complex(round(BigInt,real(z)*den), round(BigInt,imag(z)*den))
    Li, Xi = roundnum.(L), roundnum.(X)
    residual = Li*Li'
    invres = Xi*Li
    norminf(A) = maximum(sum(abs1,A[i,:]) for i in axes(A,1))
    n = size(G,1)
    r = Q(norminf(den^2*I-invres), den^2)
    r < 1 || return false, -Inf
    inverse_bound = Q(norminf(Xi),den)/(1-r)
    lambda_lower = inv(n*inverse_bound^2)
    gap = lambda_lower - norminf(G - residual .// den^2) - n*error
    gap > 0, Float64(gap)
end
