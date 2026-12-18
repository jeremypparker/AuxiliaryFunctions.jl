# LocalSOS: small, self-contained exact polynomial + SOS toolkit for *local* (window) certificates
# on the Lorenz-96 lattice. Independent of AuxiliaryFunctions internals on purpose: the point is to
# build bounded-size proofs whose data do not depend on the ring length n.
#
#   * Polynomials: Dict{Vector{Int},Q}, monomial = sorted multiset of variable labels (Q = Rational{BigInt}).
#     Labels |k| < SITE_MAX are lattice sites (x_k, k ∈ ℤ); larger labels are auxiliary scalars
#     (e.g. exterior energy s and exterior sum τ) that the lattice Lie derivative ignores.
#   * Affine polynomials in decision variables: APoly = Dict{Mono, Dict{Int,Q}} (var 0 = constant 1).
#   * SOSProblem: affine SOS constraints with optional localisers, exact elimination of every
#     forced-zero row (odd top degree, rows outside the Gram span) *before* the SDP, a two-phase
#     solve (optimum, then maximal Gram margin at a backed-off objective) and an exact rational replay
#     (rational decision values → exact residual → rational Gram by exact projection → exact LDLᵀ).

module LocalSOS

using JuMP, MosekTools, LinearAlgebra, Printf

const Q = Rational{BigInt}
const Mono = Vector{Int}
const Poly = Dict{Mono,Q}
const Aff = Dict{Int,Q}
const APoly = Dict{Mono,Aff}

const SITE_MAX = 100_000_000
const SVAR = 1_000_000_001   # exterior energy-type scalar
const TVAR = 1_000_000_002   # exterior linear-sum scalar
issite(k) = abs(k) < SITE_MAX

# ---------------------------------------------------------------- polynomials
Poly(p1::Pair, ps::Pair...) = (d = Poly(); for (m, c) in (p1, ps...); addterm!(d, sort(collect(Int, m)), Q(c)); end; d)
function addterm!(d::Poly, m::Mono, c)
    iszero(c) && return d
    v = get(d, m, zero(Q)) + c
    iszero(v) ? delete!(d, m) : (d[m] = v)
    d
end
padd(ps::Poly...) = (d = Poly(); for p in ps, (m, c) in p; addterm!(d, m, c); end; d)
pscale(p::Poly, a) = (d = Poly(); for (m, c) in p; addterm!(d, m, c * a); end; d)
psub(p::Poly, q::Poly) = padd(p, pscale(q, -1))
function pmul(p::Poly, q::Poly)
    d = Poly()
    for (m1, c1) in p, (m2, c2) in q
        addterm!(d, sort!(vcat(m1, m2)), c1 * c2)
    end
    d
end
var(k) = Poly([k] => 1)
constp(c) = Poly(Int[] => c)
pdeg(p) = isempty(p) ? 0 : maximum(length, keys(p))
vars(p) = sort!(unique(reduce(vcat, collect(keys(p)); init = Int[])))
function pderiv(p::Poly, k::Int)
    d = Poly()
    for (m, c) in p
        j = count(==(k), m); j == 0 && continue
        mm = copy(m); deleteat!(mm, findfirst(==(k), mm))
        addterm!(d, mm, c * j)
    end
    d
end
"Shift lattice sites by s (auxiliary labels untouched)."
shiftp(p::Poly, s::Int) = (d = Poly(); for (m, c) in p; addterm!(d, sort!([issite(k) ? k + s : k for k in m]), c); end; d)
"Substitute each variable label via function g(label) -> label (polynomial relabelling, may alias)."
relabel(p::Poly, g) = (d = Poly(); for (m, c) in p; addterm!(d, sort!(map(g, m)), c); end; d)
function evalp(p::Poly, x::Function)
    s = zero(Q)
    for (m, c) in p
        t = c
        for k in m; t *= x(k); end
        s += t
    end
    s
end

# ---------------------------------------------------------------- Lorenz-96 lattice
"ẋ_k = (x_{k+1} − x_{k−2}) x_{k−1} − x_k + F on ℤ."
l96f(k::Int, F::Number) = Poly(sort([k + 1, k - 1]) => 1, sort([k - 2, k - 1]) => -1, [k] => -1, Int[] => F)
"Scaled lattice: ẏ_k = β (y_{k+1} − y_{k−2}) y_{k−1} − y_k + γ  (y = x/F gives β = F, γ = 1)."
l96f(k::Int, d::NamedTuple) = Poly(sort([k + 1, k - 1]) => d.β, sort([k - 2, k - 1]) => -d.β, [k] => -1, Int[] => d.γ)
"Dynamics descriptor: scaled (y = x/F, bounds × F²) or unscaled."
l96dyn(F; scaled = true) = scaled ? (β = Q(F), γ = one(Q), scale = Q(F)^2) : (β = one(Q), γ = Q(F), scale = one(Q))
"Quadratic part of ẋ_k only."
l96B(k::Int) = Poly(sort([k + 1, k - 1]) => 1, sort([k - 2, k - 1]) => -1)
"Lattice Lie derivative L_f p = Σ_k ∂_k p f_k (sites only)."
function lie(p::Poly, F)
    d = Poly()
    for k in vars(p)
        issite(k) || continue
        dk = pderiv(p, k)
        isempty(dk) && continue
        for (m, c) in pmul(dk, l96f(k, F)); addterm!(d, m, c); end
    end
    d
end

# ---------------------------------------------------------------- monomials
"All monomials of total degree in `degs` in labels `idx`."
function monomials(idx::AbstractVector{Int}, degs)
    out = Mono[]
    for d in degs
        _ms!(out, Int[], collect(idx), 1, d)
    end
    out
end
function _ms!(out, cur, idx, st, d)
    d == 0 && (push!(out, copy(cur)); return)
    for a in st:length(idx)
        push!(cur, idx[a]); _ms!(out, cur, idx, a, d - 1); pop!(cur)
    end
end
"Monomials with weighted degree ≤ D (weights w(label))."
function wmonomials(idx::AbstractVector{Int}, D::Int, w)
    out = Mono[]
    function rec(cur, st, left)
        push!(out, copy(cur))
        for a in st:length(idx)
            wa = w(idx[a]); wa <= left || continue
            push!(cur, idx[a]); rec(cur, a, left - wa); pop!(cur)
        end
    end
    rec(Int[], 1, D)
    sort!(unique!(out); by = m -> (sum(w, m; init = 0), m))
end

# ---------------------------------------------------------------- affine polynomials
mutable struct DModel
    names::Vector{String}
end
DModel() = DModel(String[])
newvar!(M::DModel, name) = (push!(M.names, name); length(M.names))
nvars(M::DModel) = length(M.names)

aconst(p::Poly) = APoly(m => Aff(0 => c) for (m, c) in p)
"p * z (decision variable z)."
avar(p::Poly, z::Int) = APoly(m => Aff(z => c) for (m, c) in p)
function aadd!(A::APoly, B::APoly, s = 1)
    for (m, e) in B
        t = get!(A, m, Aff())
        for (k, c) in e
            v = get(t, k, zero(Q)) + s * c
            iszero(v) ? delete!(t, k) : (t[k] = v)
        end
        isempty(t) && delete!(A, m)
    end
    A
end
aadd(As::APoly...) = (R = APoly(); foreach(a -> aadd!(R, a), As); R)
ascale(A::APoly, s) = aadd!(APoly(), A, s)
"Generic polynomial Σ z_m m over `monos`; returns (APoly, Dict mono=>var)."
function generic!(M::DModel, monos, prefix)
    A = APoly(); ids = Dict{Mono,Int}()
    for m in monos
        z = newvar!(M, "$prefix[$(join(m, ','))]")
        ids[m] = z; A[copy(m)] = Aff(z => one(Q))
    end
    A, ids
end
"Apply a linear polynomial map T (Poly -> Poly) to an APoly, term by term."
function amap(T, A::APoly)
    R = APoly()
    cache = Dict{Mono,Poly}()
    for (m, e) in A
        Tm = get!(() -> T(Poly(m => 1)), cache, m)
        for (mm, c) in Tm, (k, ck) in e
            t = get!(R, mm, Aff())
            v = get(t, k, zero(Q)) + c * ck
            iszero(v) ? delete!(t, k) : (t[k] = v)
        end
    end
    filter!(p -> !isempty(p.second), R)
end
alie(A::APoly, F) = amap(p -> lie(p, F), A)
ashift(A::APoly, s) = amap(p -> shiftp(p, s), A)
"Multiply an APoly by a constant polynomial."
amul(A::APoly, p::Poly) = amap(q -> pmul(q, p), A)
"Evaluate APoly at decision values z (vector of Q, index ≥ 1)."
function aeval(A::APoly, z)
    R = Poly()
    for (m, e) in A
        s = zero(Q)
        for (k, c) in e; s += k == 0 ? c : c * z[k]; end
        addterm!(R, m, s)
    end
    R
end
avars(A::APoly) = sort!(unique(reduce(vcat, collect(keys(A)); init = Int[])))

# ---------------------------------------------------------------- SOS problem
struct Localiser
    g::Poly
    D::Int          # weighted degree cap of the multiplier's Gram basis (basis wdeg ≤ D)
end
mutable struct SOSCon
    name::String
    R::APoly
    D0::Int                     # σ0 basis weighted degree cap
    locs::Vector{Localiser}
    weight::Function
end
mutable struct SOSProblem
    M::DModel
    cons::Vector{SOSCon}
    eqs::Vector{Aff}            # extra linear equalities aff == 0
    obj::Aff                    # minimise
    lb::Dict{Int,Float64}       # simple bounds on decision vars
    ub::Dict{Int,Float64}
end
SOSProblem(M::DModel) = SOSProblem(M, SOSCon[], Aff[], Aff(), Dict(), Dict())
unitw(k) = 1
function addsos!(P::SOSProblem, name, R::APoly; D0 = nothing, locs = Localiser[], weight = unitw)
    D = D0 === nothing ? cld(maximum(m -> sum(weight, m; init = 0), keys(R); init = 0), 2) : D0
    push!(P.cons, SOSCon(name, R, D, locs, weight))
    P
end

# --- exact sparse elimination: pivots expressed via free variables --------------------------
"""
Row-reduce linear equations Σ_k c_k z_k + c_0 = 0 exactly. Returns Dict pivot => Aff (expression of the pivot
in terms of non-pivot vars and constant) or `nothing` if inconsistent.
"""
function eliminate(rows::Vector{Aff}; pivot_order = nothing)
    piv = Dict{Int,Aff}()       # z_p = expr (expr has no pivot vars)
    for r0 in rows
        r = substitute(r0, piv)
        isempty(r) && continue
        ks = [k for k in keys(r) if k != 0]
        isempty(ks) && return nothing        # 0 = c ≠ 0
        # choose pivot: highest preference (latest var by default → eliminate flux/gauge vars first)
        p = pivot_order === nothing ? maximum(ks) : argmax(k -> pivot_order(k), ks)
        cp = r[p]
        e = Aff(k => -c / cp for (k, c) in r if k != p)
        # back-substitute into existing pivots
        for (q, eq) in piv
            if haskey(eq, p)
                cq = eq[p]; delete!(eq, p)
                for (k, c) in e
                    v = get(eq, k, zero(Q)) + cq * c
                    iszero(v) ? delete!(eq, k) : (eq[k] = v)
                end
            end
        end
        piv[p] = e
    end
    piv
end
function substitute(r::Aff, piv::Dict{Int,Aff})
    out = Aff()
    for (k, c) in r
        if k != 0 && haskey(piv, k)
            for (kk, cc) in piv[k]
                v = get(out, kk, zero(Q)) + c * cc
                iszero(v) ? delete!(out, kk) : (out[kk] = v)
            end
        else
            v = get(out, k, zero(Q)) + c
            iszero(v) ? delete!(out, k) : (out[k] = v)
        end
    end
    out
end
asubst(A::APoly, piv) = filter!(p -> !isempty(p.second), APoly(m => substitute(e, piv) for (m, e) in A))

# --- Gram structure -----------------------------------------------------------------------
struct Block
    con::Int
    g::Poly          # multiplier polynomial (constp(1) for σ0)
    basis::Vector{Mono}
end
"Map row monomial → list of (block, i, j, coeff) with i ≤ j (coeff counts symmetric pair twice)."
function gram_rows(blocks::Vector{Block}, con::Int)
    rows = Dict{Mono,Vector{Tuple{Int,Int,Int,Q}}}()
    for (b, B) in enumerate(blocks)
        B.con == con || continue
        n = length(B.basis)
        for i in 1:n, j in i:n
            mij = vcat(B.basis[i], B.basis[j])
            for (gm, gc) in B.g
                m = sort!(vcat(mij, gm))
                push!(get!(rows, m, Tuple{Int,Int,Int,Q}[]), (b, i, j, (i == j ? 1 : 2) * gc))
            end
        end
    end
    rows
end

"""
Prepare: build blocks, find forced rows, eliminate exactly, prune σ0 bases by diagonal consistency
(iterate to a fixed point). Returns a NamedTuple with everything the solver and the replay need.
"""
function prepare(P::SOSProblem; verbose = true)
    blocks = Block[]
    for (c, C) in enumerate(P.cons)
        allv = sort!(unique(vcat(avars(C.R), reduce(vcat, [vars(L.g) for L in C.locs]; init = Int[]))))
        push!(blocks, Block(c, constp(1), wmonomials(allv, C.D0, C.weight)))
        for L in C.locs
            push!(blocks, Block(c, L.g, wmonomials(allv, L.D, C.weight)))
        end
    end
    local piv, rowsets, Rs
    for iter in 1:50
        eqs = copy(P.eqs)
        rowsets = [gram_rows(blocks, c) for c in eachindex(P.cons)]
        for (c, C) in enumerate(P.cons), (m, e) in C.R
            haskey(rowsets[c], m) || push!(eqs, e)
        end
        piv = eliminate(eqs)
        piv === nothing && error("forced linear equations inconsistent")
        Rs = [asubst(C.R, piv) for C in P.cons]
        # diagonal consistency (all blocks): if a row is identically zero after elimination and every
        # Gram entry feeding it is a diagonal entry with coefficients of one sign, those diagonal
        # entries vanish, so the corresponding basis elements can be dropped (sound facial reduction).
        changed = false
        drop = [falses(length(B.basis)) for B in blocks]
        for c in eachindex(P.cons), (mono, ents) in rowsets[c]
            haskey(Rs[c], mono) && continue
            all(t -> t[2] == t[3], ents) || continue
            (all(t -> t[4] > 0, ents) || all(t -> t[4] < 0, ents)) || continue
            for t in ents; drop[t[1]][t[2]] = true; end
        end
        for (b, B) in enumerate(blocks)
            any(drop[b]) || continue
            blocks[b] = Block(B.con, B.g, B.basis[.!drop[b]]); changed = true
        end
        changed || break
    end
    free = [k for k in 1:nvars(P.M) if !haskey(piv, k)]
    if verbose
        @printf("  prepare: %d decision vars, %d eliminated, %d free; blocks %s\n", nvars(P.M), length(piv),
                length(free), join([string(length(B.basis)) for B in blocks], ","))
    end
    (; blocks, piv, free, rowsets = [gram_rows(blocks, c) for c in eachindex(P.cons)], Rs)
end

function _jump_model(threads)
    m = Model(Mosek.Optimizer)
    set_silent(m)
    set_attribute(m, "MSK_IPAR_NUM_THREADS", threads)
    m
end
_jexpr(e::Aff, z) = sum((k == 0 ? Float64(c) : Float64(c) * z[k] for (k, c) in e); init = AffExpr(0.0))

"""
Solve. Phase 1 minimises the objective. Phase 2 (if `margin`) fixes the objective at
opt + backoff and maximises the smallest Gram eigenvalue t (all blocks ⪰ t·I, t ≤ tmax).
Returns (opt, status, zfree values (Float64), Gram values, prep, phase2 t).
"""
function solve(P::SOSProblem; prep = prepare(P), threads = 4, margin = true, backoff = 1e-7, tmax = 1e-2, min_margin = 1e-9, max_backoff = 1e-3,
               verbose = true)
    m = _jump_model(threads)
    nz = nvars(P.M)
    zf = Dict{Int,VariableRef}()
    for k in prep.free
        zf[k] = @variable(m, base_name = "z$k")
        haskey(P.lb, k) && set_lower_bound(zf[k], P.lb[k])
        haskey(P.ub, k) && set_upper_bound(zf[k], P.ub[k])
    end
    for (k, e) in prep.piv     # bounds on eliminated vars become constraints
        haskey(P.lb, k) && @constraint(m, _jexpr(e, zf) >= P.lb[k])
        haskey(P.ub, k) && @constraint(m, _jexpr(e, zf) <= P.ub[k])
    end
    G = [let n = length(B.basis); n == 0 ? nothing : @variable(m, [1:n, 1:n], PSD) end for B in prep.blocks]
    t = @variable(m)
    for (b, B) in enumerate(prep.blocks)
        n = length(B.basis); n == 0 && continue
        margin && @constraint(m, G[b] - t * Matrix(I, n, n) in PSDCone())
    end
    for (c, C) in enumerate(P.cons)
        rows = prep.rowsets[c]; R = prep.Rs[c]
        for (mono, ents) in rows
            lhs = haskey(R, mono) ? _jexpr(R[mono], zf) : AffExpr(0.0)
            rhs = sum(Float64(w) * G[b][i, j] for (b, i, j, w) in ents)
            @constraint(m, lhs == rhs)
        end
    end
    objx = _jexpr(substitute(P.obj, prep.piv), zf)
    # phase 1
    c1 = margin ? @constraint(m, t == 0) : nothing
    @objective(m, Min, objx)
    t0 = time(); optimize!(m); t1 = time() - t0
    st = termination_status(m)
    opt = st in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL, MOI.SLOW_PROGRESS) && has_values(m) ? objective_value(m) : NaN
    verbose && @printf("  phase1: %s  obj=%.10g  (%.2fs)\n", st, opt, t1)
    tval = 0.0
    if margin && isfinite(opt)
        delete(m, c1)
        @constraint(m, t <= tmax)
        cb = @constraint(m, objx <= opt + backoff * max(1.0, abs(opt)))
        @objective(m, Max, t)
        bo = backoff
        while true      # adaptive backoff: grow until a strictly interior Gram is found
            set_normalized_rhs(cb, opt + bo * max(1.0, abs(opt)))
            optimize!(m)
            st2 = termination_status(m)
            tval = has_values(m) ? value(t) : NaN
            verbose && @printf("  phase2: %s  margin t=%.3g at obj ≤ %.10g\n", st2, tval, opt + bo * max(1.0, abs(opt)))
            (isfinite(tval) && tval > min_margin) || bo >= max_backoff || (bo *= 10; continue)
            break
        end
    end
    zv = Dict(k => value(v) for (k, v) in zf)
    Gv = [g === nothing ? zeros(0, 0) : value.(g) for g in G]
    (; opt, status = st, zfree = zv, gram = Gv, prep, t = tval, solve_s = t1)
end

# --- exact replay ---------------------------------------------------------------------------
ratq(x::Float64; bits = 40) = Q(round(BigInt, x * big(2)^bits), big(2)^bits)

"Full rational decision vector from rounded free values (pivots computed exactly)."
function exact_z(P::SOSProblem, sol; bits = 40)
    z = Vector{Q}(undef, nvars(P.M))
    for k in sol.prep.free; z[k] = ratq(sol.zfree[k]; bits); end
    for (k, e) in sol.prep.piv
        s = zero(Q)
        for (kk, c) in e; s += kk == 0 ? c : c * z[kk]; end
        z[k] = s
    end
    z
end

"Exact LDLᵀ PSD test (with zero-pivot handling). Returns (ispsd, min pivot ratio as Float64)."
function exact_psd(A::Matrix{Q})
    n = size(A, 1); M = copy(A); minp = Inf
    for k in 1:n
        p = M[k, k]
        if p < 0
            return false, Float64(p)
        elseif iszero(p)
            any(!iszero, @view M[k, k+1:n]) && return false, 0.0
            minp = 0.0; continue
        end
        minp = min(minp, Float64(p))
        for i in k+1:n
            iszero(M[i, k]) && continue
            f = M[i, k] / p
            for j in i:n
                M[i, j] -= f * M[k, j]
                M[j, i] = M[i, j]
            end
        end
    end
    true, minp
end

"""
Exact replay. Rationalise free decision values (pivots exact), rationalise multiplier Grams, then
project σ0 Grams exactly onto the affine row constraints and test every Gram by exact LDLᵀ.
Returns (ok, objective (exact Q), z, Grams, report).
"""
function replay(P::SOSProblem, sol; bits = 40)
    prep = sol.prep
    z = exact_z(P, sol; bits)
    Gq = Matrix{Q}[]
    for (b, B) in enumerate(prep.blocks)
        A = sol.gram[b]; n = size(A, 1)
        push!(Gq, [ratq((A[i, j] + A[j, i]) / 2; bits) for i in 1:n, j in 1:n])
    end
    ok = true; rep = String[]
    for (c, C) in enumerate(P.cons)
        R = aeval(C.R, z)
        # subtract multiplier contributions exactly
        rem = copy(R)
        b0 = 0
        for (b, B) in enumerate(prep.blocks)
            B.con == c || continue
            if B.g == constp(1) && b0 == 0
                b0 = b; continue
            end
            n = length(B.basis)
            for i in 1:n, j in 1:n
                iszero(Gq[b][i, j]) && continue
                for (gm, gc) in B.g
                    addterm!(rem, sort!(vcat(B.basis[i], B.basis[j], gm)), -Gq[b][i, j] * gc)
                end
            end
        end
        # project σ0 onto rem exactly
        B = prep.blocks[b0]; n = length(B.basis); G = Gq[b0]
        cls = Dict{Mono,Vector{Tuple{Int,Int}}}()
        for i in 1:n, j in i:n
            push!(get!(cls, sort!(vcat(B.basis[i], B.basis[j])), Tuple{Int,Int}[]), (i, j))
        end
        # rows outside the σ0 span: fix them on a single-term localiser block (each entry of such a
        # block feeds exactly one row, so the correction is exact and touches nothing else)
        for m in collect(keys(rem))
            haskey(cls, m) && continue
            fixed = false
            for (b, BB) in enumerate(prep.blocks)
                (BB.con == c && b != b0 && length(BB.g) == 1) || continue
                gm, gc = first(BB.g)
                nb = length(BB.basis)
                ps = [(i, j) for i in 1:nb for j in i:nb if sort!(vcat(BB.basis[i], BB.basis[j], gm)) == m]
                isempty(ps) && continue
                δ = rem[m]; W = sum((i == j ? 1 : 2) for (i, j) in ps)
                for (i, j) in ps
                    Gq[b][i, j] += δ / (W * gc); Gq[b][j, i] = Gq[b][i, j]
                end
                addterm!(rem, m, -δ); fixed = true; break
            end
            fixed || (ok = false; push!(rep, "$(C.name): row $(m) not in Gram span (coef $(Float64(rem[m])))"))
        end
        for (m, ps) in cls
            cur = sum((i == j ? 1 : 2) * G[i, j] for (i, j) in ps)
            δ = get(rem, m, zero(Q)) - cur
            iszero(δ) && continue
            W = sum((i == j ? 1 : 2) for (i, j) in ps)
            for (i, j) in ps
                G[i, j] += δ / W; G[j, i] = G[i, j]
            end
        end
        # exact identity check
        chk = copy(rem)
        for i in 1:n, j in 1:n
            addterm!(chk, sort!(vcat(B.basis[i], B.basis[j])), -G[i, j])
        end
        isempty(chk) || (ok = false; push!(rep, "$(C.name): identity defect after projection"))
        for (b, BB) in enumerate(prep.blocks)
            BB.con == c || continue
            psd, mp = exact_psd(Gq[b])
            psd || (ok = false)
            push!(rep, @sprintf("%s block %d (size %d, g=%s): exact PSD %s, min pivot %.3g", C.name, b,
                                length(BB.basis), BB.g == constp(1) ? "1" : "loc", psd, mp))
        end
    end
    for e in P.eqs
        s = zero(Q); for (k, c) in e; s += k == 0 ? c : c * z[k]; end
        iszero(s) || (ok = false; push!(rep, "linear equality violated"))
    end
    for (k, l) in P.lb; z[k] >= Q(l) || (ok = false; push!(rep, "lb violated z$k")); end
    for (k, u) in P.ub; z[k] <= Q(u) || (ok = false; push!(rep, "ub violated z$k")); end
    objv = zero(Q); for (k, c) in P.obj; objv += k == 0 ? c : c * z[k]; end
    (; ok, obj = objv, z, gram = Gq, report = rep)
end

"""
Solve and replay, increasing the required Gram margin until the exact replay passes.
Returns (sol, rep, margin) — rep.ok tells whether an exact certificate was obtained.
"""
function solve_certified(P::SOSProblem; margins = (1e-7, 1e-6, 1e-5, 1e-4), verbose = false, kw...)
    prep = prepare(P; verbose)
    local sol, rep
    for mm in margins
        sol = solve(P; prep, min_margin = mm, verbose, kw...)
        isfinite(sol.opt) || return sol, (ok = false, obj = Q(0), z = Q[], gram = Matrix{Q}[], report = ["no solution"]), mm
        rep = replay(P, sol)
        rep.ok && return sol, rep, mm
    end
    sol, rep, last(margins)
end

end # module
