# Forced zeros and facial reduction (design pass 5, report 19 §5).
#
# A point x* is a forced zero of a :ge condition if every column of its map
# (the constant and every reduced decision) vanishes at x*. Then every feasible
# residual vanishes at x*, so Σ_j g_j(x*)·m_j(x*)ᵀQ_j m_j(x*) = 0 and, when all
# g_j(x*) ≥ 0, Q_j·m_j(x*) = 0 for every block with g_j(x*) > 0: the Gram
# matrices live on the face {Q = Fᵀ X F}, F an exact basis of
# {c : Σ c_β β(x*) = 0 for every forced zero}. This loses nothing and restores
# Slater's condition (Lorenz period bound: report 19).
#
# Points may be irrational: coordinates live in Q(√s) (`QExt`). The functional
# "vanish at x* = u + v√s" is the pair of rational rows (u, v), i.e. vanishing
# at x* and at its Galois conjugate (which is then also a forced zero, since all
# data are rational). F is a sparse exact RREF kernel with pivots on the
# lowest-degree monomials (well scaled after power-of-two scaling); a Float64
# face basis broke Hypatia in report 19.
#
# Candidates come from hints (`forced_zeros!(m, Equilibria())`, explicit points):
# equilibria are found by multistart Newton, refined in BigFloat, recognised as
# quadratic irrationals by LLL and accepted only after *exact* verification that
# every column vanishes. Runs after `Scaling` (points are mapped to scaled
# coordinates exactly). Lowering of face blocks is exact (ModP coefficients),
# so the one dependent row per forced-zero functional is dropped exactly.

# ---------------------------------------------------------------- Q(√s)

"a + b·√s with a, b rational (s a positive non-square integer; s irrelevant when b = 0)."
struct QExt <: Number
    a::Rational{BigInt}
    b::Rational{BigInt}
    s::BigInt
end
QExt(a::Union{Integer,Rational}) = QExt(Rational{BigInt}(a), zero(Rational{BigInt}), one(BigInt))
QExt(x::QExt) = x
_s(x::QExt, y::QExt) = iszero(x.b) ? y.s : iszero(y.b) ? x.s :
    (x.s == y.s ? x.s : throw(ArgumentError("QExt: mixed fields √$(x.s), √$(y.s)")))
Base.:+(x::QExt, y::QExt) = QExt(x.a + y.a, x.b + y.b, _s(x, y))
Base.:-(x::QExt, y::QExt) = QExt(x.a - y.a, x.b - y.b, _s(x, y))
Base.:-(x::QExt) = QExt(-x.a, -x.b, x.s)
function Base.:*(x::QExt, y::QExt)
    s = _s(x, y)
    return QExt(x.a * y.a + x.b * y.b * s, x.a * y.b + x.b * y.a, s)
end
function Base.inv(x::QExt)
    n = x.a^2 - x.b^2 * x.s
    iszero(n) && throw(DivideError())
    return QExt(x.a / n, -x.b / n, x.s)
end
Base.:/(x::QExt, y::QExt) = x * inv(y)
Base.:(==)(x::QExt, y::QExt) = x.a == y.a && x.b == y.b && (iszero(x.b) || x.s == y.s)
Base.iszero(x::QExt) = iszero(x.a) && iszero(x.b)
Base.isone(x::QExt) = isone(x.a) && iszero(x.b)
Base.zero(::Type{QExt}) = QExt(0)
Base.one(::Type{QExt}) = QExt(1)
Base.zero(::QExt) = QExt(0)
Base.one(::QExt) = QExt(1)
Base.promote_rule(::Type{QExt}, ::Type{<:Union{Integer,Rational}}) = QExt
Base.convert(::Type{QExt}, x::Union{Integer,Rational}) = QExt(x)
Base.:^(x::QExt, k::Integer) = Base.power_by_squaring(x, k)
Base.BigFloat(x::QExt) = BigFloat(x.a) + BigFloat(x.b) * sqrt(BigFloat(x.s))
Base.Float64(x::QExt) = Float64(BigFloat(x))
Base.sign(x::QExt) = iszero(x) ? 0 : Int(sign(BigFloat(x)))
Base.show(io::IO, x::QExt) = iszero(x.b) ? print(io, x.a) : print(io, "(", x.a, " + ", x.b, "√", x.s, ")")

"Value of a packed monomial at a point (any number type)."
function evalmono(m::PackedMono, x::AbstractVector{S}) where {S}
    v = one(S)
    for (i, e) in exponents(m)
        v *= x[i]^e
    end
    return v
end

# ---------------------------------------------------------------- recognition (LLL)

"LLL-reduce the rows of an integer matrix (δ = 3/4), exact rational Gram–Schmidt."
function _lll(Bm::Matrix{BigInt})
    b = [Bm[i, :] for i in 1:size(Bm, 1)]
    k = length(b)
    dot_(u, v) = sum(Rational{BigInt}(u[i]) * v[i] for i in eachindex(u))
    function gso()
        bs = Vector{Vector{Rational{BigInt}}}(undef, k)
        μ = zeros(Rational{BigInt}, k, k)
        for i in 1:k
            v = Rational{BigInt}.(b[i])
            for j in 1:i-1
                μ[i, j] = dot_(b[i], bs[j]) / dot_(bs[j], bs[j])
                v .-= μ[i, j] .* bs[j]
            end
            bs[i] = v
        end
        bs, μ
    end
    bs, μ = gso()
    i = 2
    iters = 0
    while i <= k && iters < 10_000
        iters += 1
        for j in i-1:-1:1
            q = round(BigInt, μ[i, j])
            if !iszero(q)
                b[i] = b[i] .- q .* b[j]
                bs, μ = gso()
            end
        end
        if dot_(bs[i], bs[i]) >= (3 // 4 - μ[i, i-1]^2) * dot_(bs[i-1], bs[i-1])
            i += 1
        else
            b[i], b[i-1] = b[i-1], b[i]
            bs, μ = gso()
            i = max(i - 1, 2)
        end
    end
    return b
end

function _squarefree(n::BigInt)
    s = one(BigInt); k = one(BigInt)
    m = n
    p = 2
    while p <= 100_000 && BigInt(p)^2 <= m
        while m % (p * p) == 0
            m ÷= p * p; k *= p
        end
        p += 1
    end
    r = isqrt(m)
    if r * r == m
        k *= r; m = one(BigInt)
    end
    return m, k          # n = k²·m
end

"""
    recognize_quadratic(v::BigFloat) -> Union{QExt,Nothing}

Find a quadratic irrational (or rational) with small coefficients equal to v
to the working precision (LLL on (1, v, v²)).
"""
function recognize_quadratic(v::BigFloat; bits::Int = 150, maxcoef = big(2)^40)
    K = big(2)^bits
    Bm = BigInt[1 0 0 round(BigInt, K); 0 1 0 round(BigInt, K * v); 0 0 1 round(BigInt, K * v^2)]
    for r in _lll(Bm)
        c0, c1, c2 = r[1], r[2], r[3]
        maximum(abs, (c0, c1, c2)) > maxcoef && continue
        if iszero(c2)
            iszero(c1) && continue
            q = QExt(-c0 // c1)
            abs(BigFloat(q) - v) < 1e-30 * (1 + abs(v)) && return q
            continue
        end
        disc = c1^2 - 4 * c2 * c0
        disc < 0 && continue
        m, k = _squarefree(disc)
        for sg in (1, -1)
            q = isone(m) ? QExt((-c1 + sg * k) // (2c2)) : QExt(-c1 // (2c2), sg * k // (2c2), m)
            abs(BigFloat(q) - v) < 1e-30 * (1 + abs(v)) && return q
        end
    end
    return nothing
end

# ---------------------------------------------------------------- equilibria

_dyn_polys(d::PolyDynamics) = d.f
function _dyn_polys(d::QuadraticDynamics)
    return [component(d, i) for i in 1:nstates(d)]
end

"""
    find_equilibria(dyn; starts = 400, seed = 1) -> Vector{Vector{QExt}}

Real equilibria with coordinates in a common Q(√s): multistart Newton
(Float64), BigFloat refinement, LLL recognition, exact verification f(x*) = 0.
Points that cannot be recognised exactly are dropped (partial lists are safe).
"""
function find_equilibria(dyn; starts::Int = 400, seed::Int = 1, maxn::Int = 40)
    n = nstates(dyn)
    n > maxn && return Vector{QExt}[]
    f = [convert_poly(SPoly{Float64,16}, p) for p in _dyn_polys(dyn)]
    fq = _dyn_polys(dyn)
    J = [[_dpoly(p, j) for j in 1:n] for p in fq]
    Jf = [[convert_poly(SPoly{Float64,16}, q) for q in row] for row in J]
    rng = MersenneTwister(seed)
    found = Vector{Vector{Float64}}()
    for s in 1:starts
        R = 10.0^rand(rng, -1.0:0.5:2.0)
        x = R .* randn(rng, n)
        ok = false
        for _ in 1:100
            F = [evaluate(p, x) for p in f]
            Jm = [evaluate(Jf[i][j], x) for i in 1:n, j in 1:n]
            if norm(F) < 1e-12 * (1 + norm(x))
                ok = true
                break
            end
            dx = try
                Jm \ F
            catch
                break
            end
            all(isfinite, dx) || break
            x = x - dx
            norm(x) > 1e8 && break
        end
        ok || continue
        any(y -> norm(y - x) < 1e-6 * (1 + norm(x)), found) || push!(found, x)
    end
    pts = Vector{Vector{QExt}}()
    setprecision(BigFloat, 512) do
        fb = [convert_poly(SPoly{BigFloat,16}, p) for p in fq]
        Jb = [[convert_poly(SPoly{BigFloat,16}, q) for q in row] for row in J]
        for x0 in found
            x = BigFloat.(x0)
            for _ in 1:12
                F = [evaluate(p, x) for p in fb]
                Jm = [evaluate(Jb[i][j], x) for i in 1:n, j in 1:n]
                x = x - Jm \ F
            end
            p = QExt[]
            for v in x
                q = recognize_quadratic(v)
                q === nothing && break
                push!(p, q)
            end
            length(p) == n || continue
            try
                all(iszero(evaluate_q(fi, p)) for fi in fq) || continue
            catch e
                e isa ArgumentError || rethrow()       # mixed quadratic fields
                continue
            end
            push!(pts, p)
        end
    end
    return pts
end

"∂p/∂x_j exactly."
function _dpoly(p::SPoly{T,B}, j::Int) where {T,B}
    acc = Dict{PackedMono{B},T}()
    w = MonoWork()
    for (m, c) in p.terms
        diff_mono!(acc, j, m, c, w)
    end
    return SPoly{T,B}(acc)
end

function evaluate_q(p::SPoly, x::AbstractVector{QExt})
    acc = QExt(0)
    for (m, c) in p.terms
        acc += QExt(Rational{BigInt}(c)) * evalmono(m, x)
    end
    return acc
end

# ---------------------------------------------------------------- user API

"Hint: the real equilibria of the state dynamics (for Lie-derivative obligations)."
struct Equilibria end

"""
    forced_zeros!(m, hint)

Declare candidate forced zeros: `Equilibria()` or a vector of points (each a
vector of exact numbers or `QExt`). Candidates are verified exactly by the
`ForcedZeros` pass (every column must vanish) before any face is taken.
"""
function forced_zeros!(m, hint)
    p = aux(m)
    _check_open(p)
    push!(get!(() -> Any[], p.options, :forced_zeros), hint)
    return hint
end

"Declare candidate forced zeros with `@forced_zeros m hint`. See [`forced_zeros!`](@ref)."
macro forced_zeros(m, hint)
    return :(forced_zeros!($(esc(m)), $(esc(hint))))
end

_candidates(ir, ::Equilibria) = (d = get(ir.options, :dynamics, nothing); d === nothing ? Vector{QExt}[] : find_equilibria(d))
_candidates(ir, pts::AbstractVector) = [QExt[QExt(v) for v in p] for p in pts]

# ---------------------------------------------------------------- pass

"Restrict Gram matrices to exact faces after verifying candidate zeros from [`forced_zeros!`](@ref)."
Base.@kwdef struct ForcedZeros <: AbstractPass
    maxbasis::Int = 5000
end

"Rows (u and √s parts) of the evaluation functionals of `pts` on `basis`."
function _eval_rows(basis, pts)
    rows = Vector{Vector{Rational{BigInt}}}()
    for p in pts
        vals = [evalmono(m, p) for m in basis]
        push!(rows, [v.a for v in vals])
        any(v -> !iszero(v.b), vals) && push!(rows, [v.b for v in vals])
    end
    return rows
end

_isrational(y::AbstractVector{QExt}) = all(v -> iszero(v.b), y)
"Galois conjugate a − b√s of each coordinate."
_conjugate(y::AbstractVector{QExt}) = [QExt(v.a, -v.b, v.s) for v in y]

"Exact kernel basis F (k × n) of the rows, pivots on the columns in `order` first."
function _face_basis(rows, n, order, ::Type{T}) where {T}
    E = reduce(vcat, [permutedims(r[order]) for r in rows])   # columns in pivot-preference order
    m = size(E, 1)
    piv = Int[]
    r = 1
    for j in 1:n
        r > m && break
        k = findfirst(i -> !iszero(E[i, j]), r:m)
        k === nothing && continue
        k += r - 1
        E[r, :], E[k, :] = E[k, :], E[r, :]
        E[r, :] ./= E[r, j]
        for i in 1:m
            i == r && continue
            iszero(E[i, j]) || (E[i, :] .-= E[i, j] .* E[r, :])
        end
        push!(piv, j); r += 1
    end
    free = setdiff(1:n, piv)
    I_ = Int[]; J_ = Int[]; V_ = T[]
    for (k, j) in enumerate(free)
        push!(I_, k); push!(J_, order[j]); push!(V_, one(T))
        for (pr, pj) in enumerate(piv)
            iszero(E[pr, j]) && continue
            push!(I_, k); push!(J_, order[pj]); push!(V_, convert(T, -E[pr, j]))
        end
    end
    return sparse(I_, J_, V_, length(free), n), length(piv)
end

function run_pass!(p::ForcedZeros, ir::ProblemIR{T,B}) where {T,B}
    @_timed_pass ir passname(p) begin
        hints = get(ir.options, :forced_zeros, Any[])
        if isempty(hints)
            ("no hints", (; npoints = 0))
        else
            cands = reduce(vcat, [_candidates(ir, h) for h in hints]; init = Vector{QExt}[])
            u = get(ir.options, :scales, nothing)
            npts = 0
            restricted = 0; dropped_dims = 0; skipped_conj = 0
            accepted = Vector{QExt}[]
            for c in ir.conditions
                (c.sense == :ge && !isempty(c.blocks)) || continue
                # orbit-representative rows hold one coefficient per orbit: the columns cannot be
                # evaluated at a point, and the averaged lowering has no face-block counterpart
                get(c.info, :orbit_rows, false) && throw(ArgumentError(
                    "ForcedZeros: condition $(c.name) uses orbit-representative rows (a non-diagonal symmetry is " *
                    "declared); forced zeros are not yet supported there. Drop the symmetry or the forced-zero hints."))
                any(b -> b.U !== nothing, c.blocks) && continue           # symmetry-adapted: not supported
                ys = Vector{Vector{QExt}}()
                for x in cands
                    y = (u === nothing || !get(c.info, :scaled, false)) ? x :
                        [x[i] * QExt(_pow2(Rational{BigInt}, -u[i])) for i in eachindex(x)]
                    length(y) >= ir.nvars || continue
                    _is_forced_zero(c, y) || continue
                    any(g -> sign(evaluate_q(g, y)) < 0, c.localisers) && continue
                    any(h -> !iszero(evaluate_q(h, y)), c.equalities) && continue
                    push!(ys, y)
                end
                isempty(ys) && continue
                npts = max(npts, length(ys))
                append!(accepted, ys)
                for (bi, b) in enumerate(c.blocks)
                    b.F === nothing || continue
                    length(b.basis) > p.maxbasis && continue
                    # the localiser of this block must be positive at the zero (σ_j g_j(y) = 0 forces σ_j(y) = 0
                    # only where g_j(y) > 0). A rational face basis vanishing at y = a + b√s also vanishes at
                    # its conjugate, so an irrational zero is used only if the conjugate is admissible too.
                    blk_ok(y) = (b.localiser == 0 || sign(evaluate_q(c.localisers[b.localiser], y)) > 0) &&
                                !any(g -> sign(evaluate_q(g, y)) < 0, c.localisers)
                    yb = [y for y in ys if blk_ok(y) && (_isrational(y) || blk_ok(_conjugate(y)))]
                    nconj = count(y -> blk_ok(y) && !_isrational(y) && !blk_ok(_conjugate(y)), ys)
                    nconj > 0 && (skipped_conj += nconj)
                    isempty(yb) && continue
                    rows = _eval_rows(b.basis, yb)
                    order = sortperm(b.basis; by = m -> (degree(m), m))
                    F, rk = _face_basis(rows, length(b.basis), order, T)
                    rk == 0 && continue
                    # optional power-of-two row scaling of the face basis (Gram diagonal balancing,
                    # `set_gram_scales!`): exact congruence X → D⁻¹XD⁻¹
                    gsc = get(something(get(ir.options, :gram_scales, nothing), Dict()), (c.name, bi), nothing)
                    if gsc isa AbstractVector && length(gsc) == size(F, 1)
                        F = sparse(Diagonal([_pow2(T, k) for k in gsc])) * F
                    elseif gsc isa AbstractMatrix && size(gsc) == (size(F, 1), size(F, 1))
                        # exact rational change of face basis F → R·F (R invertible, e.g. a rounded
                        # Cholesky factor of a previous Gram matrix: the new Gram is ≈ I)
                        F = sparse(convert(Matrix{T}, gsc)) * F
                    end
                    b.F = F
                    restricted += 1; dropped_dims += rk
                end
                c.info[:forced_zeros] = ys
            end
            ("$(length(cands)) candidates, $npts forced zeros; $restricted blocks restricted (−$dropped_dims dims)" *
                (skipped_conj > 0 ? "; $skipped_conj irrational zeros skipped (conjugate outside the domain)" : ""),
                (; npoints = npts, points = accepted, ncandidates = length(cands), restricted, dropped_dims, skipped_conj))
        end
    end
end

"Does every column of A vanish exactly at y?"
function _is_forced_zero(c::ConditionIR{T,B}, y::Vector{QExt}) where {T,B}
    vals = Vector{Union{Nothing,QExt}}(nothing, length(c.monos))
    for A in (c.A, param_matrix(c))
        A === nothing && continue
        rv = rowvals(A); nzv = nonzeros(A)
        for j in 1:size(A, 2)
            acc = QExt(0)
            for k in nzrange(A, j)
                r = rv[k]
                v = vals[r]
                v === nothing && (v = vals[r] = evalmono(c.monos[r], y))
                acc += QExt(Rational{BigInt}(nzv[k])) * v
            end
            iszero(acc) || return false
        end
    end
    return true
end

# ---------------------------------------------------------------- lowering of face blocks

"""
Lower a face block exactly: σ = (F m)ᵀ X (F m) (times the localiser), X ⪰ 0 of size
size(F, 1) (X = Y + t·I with a margin t). Coefficients are exact (ModP copies) so
the evaluation-functional dependencies are removed by the exact row check.
"""
function _lower_face_block!(model, blk::GramBlock{B}, g, isrep, rowof, posof, Ir, Jc, Vv, Vp, grams, bsizes, w, tpos) where {B}
    F = blk.F
    k = size(F, 1)
    if k == 0                       # the face is {0}: the block contributes nothing
        push!(grams, Matrix{JuMP.VariableRef}(undef, 0, 0)); push!(bsizes, 0)
        return
    end
    X = _psd_block(model, k)
    push!(grams, X); push!(bsizes, k)
    TB = Rational{BigInt}
    Ft = sparse(transpose(F))
    bp = Vector{SPoly{TB,B}}(undef, k)
    for p in 1:k
        q = SPoly{TB,B}()
        for kk in nzrange(Ft, p)
            addto!(q.terms, blk.basis[rowvals(Ft)[kk]], TB(nonzeros(Ft)[kk]))
        end
        bp[p] = g === nothing ? q : q * convert_poly(SPoly{TB,B}, g)
    end
    bq = g === nothing ? bp : [begin
        q = SPoly{TB,B}()
        for kk in nzrange(Ft, p)
            addto!(q.terms, blk.basis[rowvals(Ft)[kk]], TB(nonzeros(Ft)[kk]))
        end
        q
    end for p in 1:k]
    for a in 1:k, b in a:k
        prod = bp[a] * bq[b]
        mult = a == b ? 1 : 2
        vi = 0
        for (mm, cc) in prod.terms
            isrep(mm) || continue
            vi == 0 && (vi = posof(JuMP.index(_gram_entry(X, a, b))))
            r = rowof(mm)
            push!(Ir, r); push!(Jc, vi); push!(Vv, -mult * Float64(cc)); push!(Vp, -ModP(mult) * ModP(cc))
            if a == b && tpos != 0
                push!(Ir, r); push!(Jc, tpos); push!(Vv, -Float64(cc)); push!(Vp, -ModP(cc))
            end
        end
    end
    return
end

"""
    set_gram_scales!(m, scales) -> scales

Before compilation, store basis scales or transforms for the `ForcedZeros`
pass. Use a dictionary keyed by `(condition name, block index)`. Values are
integer log₂ scales from [`gram_scales_from`](@ref) or rational basis transforms
from [`gram_transforms_from`](@ref), typically taken from a solved model with
the same Gram block structure. The pass applies an exact basis change.
"""
function set_gram_scales!(m, scales::Dict)
    aux(m).options[:gram_scales] = scales
    return scales
end

"log2 face-row scales that balance the Gram diagonals of a solved model (cumulative with its own scales)."
function gram_scales_from(m)
    cp = compiled(m)
    old = something(get(aux(m).options, :gram_scales, nothing), Dict())
    out = Dict{Tuple{String,Int},Vector{Int}}()
    tm = margin_variable(aux(m))
    tv = tm === nothing ? 0.0 : JuMP.value(tm)
    for (ci, c) in enumerate(cp.ir.conditions), (bi, b) in enumerate(c.blocks)
        b.F === nothing && continue
        X = cp.conditions[ci].grams[bi]
        dg = X isa JuMP.VariableRef ? [JuMP.value(X)] : [JuMP.value(X[i, i]) for i in axes(X, 1)]
        dg = max.(dg .+ tv, 1e-30)
        k0 = get(old, (c.name, bi), zeros(Int, length(dg)))
        out[(c.name, bi)] = k0 .+ round.(Int, log2.(sqrt.(dg)))
    end
    return out
end

"Dyadic rounding with `bits` significant bits relative to `scale`."
_dyadic(x::Float64, scale::Float64, bits::Int) = (e = exponent(scale) - bits; rationalize(BigInt, round(x * 2.0^-e)) * (big(2)//1)^e)

"""
    gram_transforms_from(m; bits = 24, reg = 1e-12) -> Dict

Exact rational face-basis transforms R (cumulative with the model's own) that turn the
Gram matrices X of a solved model into ≈ I: R = round(Lᵀ) with X + reg·tr(X)/k·I = L·Lᵀ,
entries rounded to `bits` significant bits per row. Pass to `set_gram_scales!` before
the next compile (applied exactly by `ForcedZeros`).
"""
function gram_transforms_from(m; bits::Int = 24, reg::Float64 = 1e-12)
    cp = compiled(m)
    old = something(get(aux(m).options, :gram_scales, nothing), Dict())
    out = Dict{Tuple{String,Int},Any}()
    tm = margin_variable(aux(m))
    tv = tm === nothing ? 0.0 : JuMP.value(tm)
    for (ci, c) in enumerate(cp.ir.conditions), (bi, b) in enumerate(c.blocks)
        b.F === nothing && continue
        Xv = cp.conditions[ci].grams[bi]
        X = Xv isa JuMP.VariableRef ? fill(JuMP.value(Xv), 1, 1) : Matrix(JuMP.value.(Xv))
        k = size(X, 1)
        X = Symmetric(X + (tv + reg * max(tr(X), 1e-300) / k) * I)
        F = cholesky(X; check = false)
        issuccess(F) || continue
        Lt = Matrix(F.U)                              # X = UᵀU,  b' = U·b  ⇒  X' = I
        R = zeros(Rational{BigInt}, k, k)
        for i in 1:k
            sc = maximum(abs, Lt[i, :])
            for j in i:k
                R[i, j] = _dyadic(Lt[i, j], sc, bits)
            end
            iszero(R[i, i]) && (R[i, i] = 1)
        end
        R0 = get(old, (c.name, bi), nothing)
        if R0 isa AbstractVector
            R = R * Diagonal([(big(2)//1)^e for e in R0])
        elseif R0 isa AbstractMatrix
            R = R * R0
        end
        out[(c.name, bi)] = R
    end
    return out
end
