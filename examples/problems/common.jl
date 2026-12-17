# Dependency-free helpers for the problem data format (see README.md).
# Polynomials are Vector{Pair{Vector{Int},T}}: sorted multiset monomial => coefficient.
# Safe to include more than once.

if !@isdefined(PROBLEM_FORMAT)

const PROBLEM_FORMAT = 1

coefftype(p) = isempty(p) ? Int : mapreduce(t -> typeof(t.second), promote_type, p)

"Sort and merge terms, drop zeros."
function canon(p)
    T = coefftype(p)
    d = Dict{Vector{Int},T}()
    for (m, c) in p
        iszero(c) && continue
        k = issorted(m) ? m : sort(m)
        d[k] = get(d, k, zero(T)) + c
    end
    out = Pair{Vector{Int},T}[k => v for (k, v) in d if !iszero(v)]
    sort!(out; by = t -> (length(t.first), t.first))
    out
end

poly(terms::Pair...) = canon(collect(Pair{Vector{Int},Any}, terms))
pvar(i, c = 1) = [[i] => c]
constpoly(c) = [Int[] => c]
padd(ps...) = canon(reduce(vcat, [collect(Pair{Vector{Int},Any}, p) for p in ps]; init = Pair{Vector{Int},Any}[]))
pscale(p, a) = canon([m => a * c for (m, c) in p])
psub(p, q) = padd(p, pscale(q, -1))
function pmul(p, q)
    out = Pair{Vector{Int},Any}[]
    for (m1, c1) in p, (m2, c2) in q
        push!(out, sort!(vcat(m1, m2)) => c1 * c2)
    end
    canon(out)
end
poly_degree(p) = isempty(p) ? 0 : maximum(length(t.first) for t in p)
iszeropoly(p) = isempty(canon(p))
sumsq(idx; c = 1) = canon([[i, i] => c for i in idx])

"∂p/∂x_i"
function pderiv(p, i)
    out = Pair{Vector{Int},Any}[]
    for (m, c) in p
        k = count(==(i), m)
        k == 0 && continue
        mm = copy(m)
        deleteat!(mm, findfirst(==(i), mm))
        push!(out, mm => k * c)
    end
    canon(out)
end

function eval_poly(p, x)
    s = 0.0
    for (m, c) in p
        t = Float64(c)
        for i in m
            t *= x[i]
        end
        s += t
    end
    s
end

"Merge repeated quadratic entries and order j ≤ k."
function canon_quadratic(dyn)
    dyn.form == :quadratic || return dyn
    T = promote_type(eltype(dyn.c), isempty(dyn.L) ? Int : typeof(dyn.L[1][3]),
                     isempty(dyn.B) ? Int : typeof(dyn.B[1][4]))
    Ld = Dict{Tuple{Int,Int},T}()
    for (i, j, a) in dyn.L
        Ld[(i, j)] = get(Ld, (i, j), zero(T)) + a
    end
    Bd = Dict{Tuple{Int,Int,Int},T}()
    for (i, j, k, b) in dyn.B
        key = j <= k ? (i, j, k) : (i, k, j)
        Bd[key] = get(Bd, key, zero(T)) + b
    end
    L = sort!([(i, j, a) for ((i, j), a) in Ld if !iszero(a)])
    B = sort!([(i, j, k, b) for ((i, j, k), b) in Bd if !iszero(b)])
    (form = :quadratic, n = dyn.n, c = Vector{T}(dyn.c), L = L, B = B)
end

"Term form of the dynamics (f[i] as Poly)."
function to_terms(dyn; part = :all)
    if dyn.form == :terms
        part == :all && return dyn
        return (form = :terms, n = dyn.n, f = [canon(filter(t -> length(t.first) == 2, fi)) for fi in dyn.f])
    end
    f = [Pair{Vector{Int},Any}[] for _ in 1:dyn.n]
    if part == :all
        for i in 1:dyn.n
            iszero(dyn.c[i]) || push!(f[i], Int[] => dyn.c[i])
        end
        for (i, j, a) in dyn.L
            push!(f[i], [j] => a)
        end
    end
    for (i, j, k, b) in dyn.B
        push!(f[i], sort([j, k]) => b)
    end
    (form = :terms, n = dyn.n, f = canon.(f))
end
quadratic_part(dyn) = to_terms(dyn; part = :quadratic)

function eval_f(dyn, x)
    if dyn.form == :terms
        return [eval_poly(fi, x) for fi in dyn.f]
    end
    y = Float64.(dyn.c)
    for (i, j, a) in dyn.L
        y[i] += a * x[j]
    end
    for (i, j, k, b) in dyn.B
        y[i] += b * x[j] * x[k]
    end
    y
end

"Exact Lie derivative f·∇p (term-form arithmetic; for tests and small n)."
function lie(p, dyn)
    d = to_terms(dyn)
    out = Pair{Vector{Int},Any}[]
    vars = unique(reduce(vcat, [t.first for t in p]; init = Int[]))
    for i in vars
        i <= d.n || continue  # time or non-dynamic variables
        append!(out, pmul(pderiv(p, i), d.f[i]))
    end
    canon(out)
end

"p(Sx) where (Sx)_j = sign[j]·x[perm[j]]."
function substitute(p, perm, sign)
    canon([sort!([perm[i] for i in m]) => c * prod((sign[i] for i in m); init = 1) for (m, c) in p])
end

"Exact check that x ↦ Sx is a symmetry of the dynamics: f(Sx) = S f(x)."
function is_equivariant(dyn, perm, sign)
    d = to_terms(dyn)
    n = d.n
    for i in 1:n
        lhs = substitute(d.f[i], perm, sign)          # f_i(Sx)
        rhs = pscale(d.f[perm[i]], sign[i])           # (S f(x))_i = sign_i f_{perm_i}(x)
        iszeropoly(psub(lhs, rhs)) || return false
    end
    true
end
is_invariant(p, perm, sign) = iszeropoly(psub(substitute(p, perm, sign), p))

"All monomials (multisets) in variables `idx` of total degree in `degs`."
function monomial_list(idx::AbstractVector{Int}, degs)
    out = Vector{Int}[]
    for d in degs
        d == 0 && (push!(out, Int[]); continue)
        _multisets!(out, Int[], idx, 1, d)
    end
    out
end
function _multisets!(out, cur, idx, start, d)
    if d == 0
        push!(out, copy(cur)); return
    end
    for a in start:length(idx)
        push!(cur, idx[a]); _multisets!(out, cur, idx, a, d - 1); pop!(cur)
    end
end

function rk4(dyn, x0, T, dt)
    x = Float64.(x0); traj = [copy(x)]
    for _ in 1:round(Int, T / dt)
        k1 = eval_f(dyn, x); k2 = eval_f(dyn, x .+ dt / 2 .* k1)
        k3 = eval_f(dyn, x .+ dt / 2 .* k2); k4 = eval_f(dyn, x .+ dt .* k3)
        x = x .+ dt / 6 .* (k1 .+ 2k2 .+ 2k3 .+ k4); push!(traj, copy(x))
    end
    traj
end

"""
    ref_check(P, bound; rtol = 1e-6) -> String

Validity check of a computed bound against `P.reference` entries of kind `:sharp`,
`:estimate` or `:exact` (values attained by some invariant set / trajectory, so no valid
bound may cross them). Returns "" if fine, else "REF-VIOLATION: ...".
"""
function ref_check(P, bound; rtol = 1e-6)
    (bound isa Real && isfinite(bound)) || return ""
    for r in P.reference
        r.kind in (:sharp, :estimate, :exact) || continue
        v = Float64(r.value); tol = rtol * max(1.0, abs(v))
        if P.direction == :upper && bound < v - tol
            return "REF-VIOLATION: upper bound $(bound) < $(r.kind) value $(v)"
        elseif P.direction == :lower && bound > v + tol
            return "REF-VIOLATION: lower bound $(bound) > $(r.kind) value $(v)"
        end
    end
    ""
end

"Fill defaults so every problem NamedTuple has every common field."
function make_problem(; name, kind, params, n, nvars = n, varnames = ["x$i" for i in 1:nvars],
        dynamics, observable = nothing, direction = :upper, sets = (Ω = (ineq = [], eq = []),),
        degree, ansatz = (;), time = nothing, conserved = [], symmetries = [], reference = [],
        notes = "", extra...)
    (; format = PROBLEM_FORMAT, name, kind, params, n, nvars, varnames, dynamics, observable,
       direction, sets, degree, ansatz, time, conserved, symmetries, reference, notes, extra...)
end

end # if
