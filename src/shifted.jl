# Linear-fibre (shifted-spectrum) Lyapunov bounds, invariant sub-bundles and the
# a posteriori certificate check (report 14 §3, report 26).
#
# Shifted spectrum. For a linear fibre ẇ = A(x)w (Tangent or Compound, not
# projective) a metric U(x) ⪰ I with
#
#     2βU − L U ⪰ 0,     L U = f·∇U + AᵀU + UA      (i.e. 2β·wᵀUw − Lie(wᵀUw) ≥ 0)
#
# on an invariant set proves |w(t)| ≤ C e^{βt}|w(0)|, so every sum of the top k
# Lyapunov exponents (k = compound order) is ≤ β. The rows are w-quadratic
# (C(m+1,2) forms) instead of the projective formulation's w-quartic ones
# (C(m+3,4)): at P8 k = 1 that is 21 instead of 126 forms per x-monomial. The
# price is bilinearity in β, handled by bisection on β with a feasibility SDP
# that maximises a margin s:
#
#     U − q(w) ≥ 0,    C·c(x)·q(w) − U ≥ 0,    2βU − Lie(U) − s·q(w) ≥ 0,   max s
#
# (q(w) = |w|², C the cap, c(x) an optional cap weight for unbounded domains).
# With c ≡ 1 the cap gives certified Newton steps (2(β−δ)U − LU ⪰ (s − 2δC)q):
# a margin s > 0 at β proves the bound β − s/(2C); a margin s < 0 shows that no
# metric in the capped family works below β + |s|/(2C).
#
# Invariant sub-bundles. `Subbundle(Compound(x, k), W)` restricts a linear fibre
# to the constant subspace span(W) after checking A(x)·span W ⊆ span W exactly;
# the fibre coordinates are the coefficients y in z = W y. For a flow
# preserving a constant 2-form Ω (ΩDf + DfᵀΩ = 0: `conserved_two_forms`), the
# primitive k-vectors ker(ι_Ω : Λᵏ → Λᵏ⁻²) form such a subspace
# (`primitive_subbundle`). The top Oseledets k-plane of a symplectic flow is
# isotropic (k ≤ n/2) and hence primitive, so the restriction keeps the sum of
# the top k exponents while shrinking Λ²R⁶ from 15 to 14 and Λ³R⁶ from 20 to 14
# coordinates.

# ------------------------------------------------------------------ exact linear algebra
"Reduced row echelon form over QQ (in place); returns the pivot columns."
function _rref!(M::Matrix{QQ})
    r = 0
    piv = Int[]
    nr, nc = size(M)
    for c in 1:nc
        r == nr && break
        p = findfirst(i -> !iszero(M[i, c]), r+1:nr)
        p === nothing && continue
        p += r
        r += 1
        if p != r
            M[r, :], M[p, :] = M[p, :], M[r, :]
        end
        M[r, :] ./= M[r, c]
        for i in 1:nr
            (i == r || iszero(M[i, c])) && continue
            M[i, :] .-= M[i, c] .* M[r, :]
        end
        push!(piv, c)
    end
    return piv
end

"Exact null space of M (columns), one basis vector per free column (identity there)."
function _nullspace(M::AbstractMatrix)
    R = Matrix{QQ}(QQ.(M))
    piv = _rref!(R)
    nc = size(R, 2)
    free = setdiff(1:nc, piv)
    N = zeros(QQ, nc, length(free))
    for (j, fc) in enumerate(free)
        N[fc, j] = 1
        for (i, pc) in enumerate(piv)
            N[pc, j] = -R[i, fc]
        end
    end
    return N
end

"Primitive integer scaling of a rational vector/matrix (first nonzero entry positive)."
function _primitive(v::AbstractArray{QQ})
    nz = filter(!iszero, vec(v))
    isempty(nz) && return v
    d = lcm(denominator.(nz)); g = gcd(numerator.(nz .* d))
    s = sign(first(nz))
    return v .* (d // g) .* s
end

# ------------------------------------------------------------------ sub-bundles
"""
    subbundle_basis(W) -> Matrix{QQ}

Normal form of a basis of span(W): columns spanning the same space with an
identity on pivot rows (so the restricted cocycle is A[pivots, :]·W).
"""
subbundle_basis(W::AbstractMatrix) = _subbundle(W)[1]
function _subbundle(W::AbstractMatrix)
    R = Matrix{QQ}(QQ.(permutedims(W)))
    piv = _rref!(R)
    return permutedims(R[1:length(piv), :]), piv
end

"""
    Subbundle(kind, W)

The linear fibre `kind` (`Tangent(x)` or `Compound(x, k)`) restricted to the
constant subspace span(W) ⊆ R^m (W is m × r, exact). `fibre!` checks invariance
A(x)·W = W·Ã(x) exactly and uses the r coordinates y of z = W y with ẏ = Ã(x)y.
"""
struct Subbundle <: FibreKind
    kind::FibreKind
    W::Matrix{QQ}
end
Subbundle(kind::FibreKind, W::AbstractMatrix) = Subbundle(kind, Matrix{QQ}(QQ.(W)))
Base.getproperty(s::Subbundle, f::Symbol) = f === :x ? getfield(s, :kind).x : getfield(s, f)

function fibre_cocycle(kind::Subbundle, J::AbstractMatrix{KnownPoly})
    A, _, k = fibre_cocycle(kind.kind, J)
    W, piv = _subbundle(kind.W)
    m, r = size(W)
    m == size(A, 1) || throw(ArgumentError("sub-bundle basis has $m rows, the fibre has dimension $(size(A, 1))"))
    r >= 1 || throw(ArgumentError("empty sub-bundle"))
    mulW(i, b) = KnownPoly(sum((W[j, b] * A[i, j].p for j in 1:m if !iszero(W[j, b]) && !iszero(A[i, j])); init = KP()))
    Ar = [mulW(piv[a], b) for a in 1:r, b in 1:r]
    for i in 1:m, b in 1:r                       # exact invariance: (A W)[i, b] == (W Ã)[i, b]
        lhs = mulW(i, b)
        rhs = KnownPoly(sum((W[i, c] * Ar[c, b].p for c in 1:r if !iszero(W[i, c])); init = KP()))
        lhs == rhs || throw(ArgumentError("span(W) is not invariant under the fibre cocycle (row $i, column $b)"))
    end
    return Ar, [[a] for a in 1:r], k
end

"""
    conserved_two_forms(m, x) -> Vector{Matrix{QQ}}

Basis of the constant antisymmetric Ω with Ω·Df(x) + Df(x)ᵀ·Ω ≡ 0, i.e. the
2-forms preserved by the tangent flow of the states `x` (exact; e.g. the
symplectic form of a Hamiltonian system, none for a dissipative one).
"""
function conserved_two_forms(m, x::AbstractVector{AuxVar})
    p = aux(m)
    states = [v.index for v in x]
    J = _jacobian(p.dynamics, states)
    n = length(states)
    pairs = [(i, j) for i in 1:n for j in i+1:n]
    pid = Dict(pr => u for (u, pr) in enumerate(pairs))
    # Ω[i, j] = u_{(i,j)} (i < j), −u_{(j,i)} (i > j), 0 on the diagonal
    om(i, j) = i == j ? nothing : i < j ? (pid[(i, j)], 1) : (pid[(j, i)], -1)
    rows = Dict{Tuple{Int,Int,KMono},Dict{Int,QQ}}()
    function addeq!(a, b, i, j, P::KnownPoly)        # contribution Ω[i, j]·P to entry (a, b)
        o = om(i, j); o === nothing && return
        u, s = o
        for (mono_, c) in P.p.terms
            d = get!(() -> Dict{Int,QQ}(), rows, (a, b, mono_))
            d[u] = get(d, u, zero(QQ)) + s * c
        end
    end
    for a in 1:n, b in a+1:n, c in 1:n
        addeq!(a, b, a, c, J[c, b])                   # (ΩJ)[a, b] = Σ_c Ω[a, c] J[c, b]
        addeq!(a, b, c, b, J[c, a])                   # (JᵀΩ)[a, b] = Σ_c J[c, a] Ω[c, b]
    end
    M = zeros(QQ, max(length(rows), 1), length(pairs))
    for (r, d) in enumerate(values(rows)), (u, c) in d
        M[r, u] = c
    end
    N = _nullspace(M)
    out = Matrix{QQ}[]
    for col in eachcol(N)
        Ω = zeros(QQ, n, n)
        for (u, (i, j)) in enumerate(pairs)
            Ω[i, j] = col[u]; Ω[j, i] = -col[u]
        end
        push!(out, _primitive(Ω))
    end
    return out
end

"""
    primitive_subbundle(Ω, k) -> Matrix{QQ}

Basis (columns, in the lexicographic k-subset coordinates of `Compound`) of the
primitive k-vectors ker(ι_Ω : Λᵏ → Λᵏ⁻²) for a constant 2-form Ω (n × n,
antisymmetric). If the tangent flow preserves Ω (`conserved_two_forms`) this
subspace is invariant under the k-th compound. For k < 2 it is everything.
"""
function primitive_subbundle(Ω::AbstractMatrix, k::Integer)
    n = size(Ω, 1)
    S = _ksubsets(n, k)
    k < 2 && return Matrix{QQ}(I, length(S), length(S))
    T = _ksubsets(n, k - 2)
    tpos = Dict(t => i for (i, t) in enumerate(T))
    C = zeros(QQ, length(T), length(S))
    for (b, Iset) in enumerate(S), r in 1:k, s in r+1:k
        w = Ω[Iset[r], Iset[s]]
        iszero(w) && continue
        rest = [Iset[t] for t in 1:k if t != r && t != s]
        C[tpos[rest], b] += (isodd(r + s + 1) ? -1 : 1) * QQ(w)
    end
    return _nullspace(C)
end

# ------------------------------------------------------------------ certificate check
"Residual f(x*) of an `f ∈ Zeros` constraint, evaluated from the variable values (not the solver's activity)."
function _constraint_residual(m, cref)
    f = MOI.get(JuMP.backend(m), MOI.ConstraintFunction(), JuMP.index(cref))
    vals = Dict{MOI.VariableIndex,Float64}()
    val(vi) = get!(() -> JuMP.value(JuMP.VariableRef(m, vi)), vals, vi)
    out = copy(f.constants)
    for t in f.terms
        out[t.output_index] += t.scalar_term.coefficient * val(t.scalar_term.variable)
    end
    return out
end

"""
    certificate_check(m) -> Vector{NamedTuple}

A posteriori check of a solved compiled model, per condition: the largest
coefficient-matching residual |A[1;z] − Σ Gram products| over the emitted rows
(`max_residual`), the smallest Gram eigenvalue over its blocks (`min_eig`) and
the largest Gram entry (`max_gram`).
"""
function certificate_check(m)
    cp = compiled(m)
    cp === nothing && throw(ArgumentError("model not compiled"))
    out = NamedTuple[]
    link = get(m.ext, :shifted_parameter_link, nothing)
    for c in Iterators.flatten((cp.conditions, link === nothing ? () : (link.row,)))
        r = c.constraint === nothing ? Float64[] : _constraint_residual(m, c.constraint)
        c.row_scales === nothing || (r ./= c.row_scales)
        eig = Inf; gmax = 0.0
        for Q in c.grams
            if Q isa JuMP.VariableRef
                v = JuMP.value(Q); eig = min(eig, v); gmax = max(gmax, abs(v))
            else
                V = JuMP.value.(Q)
                eig = min(eig, eigmin(Hermitian(Matrix(V))))
                gmax = max(gmax, maximum(abs, V))
            end
        end
        push!(out, (name = c.name, rows = c.nrows, max_residual = maximum(abs, r; init = 0.0),
                    min_eig = eig, max_gram = gmax))
    end
    return out
end

# ------------------------------------------------------------------ shifted-spectrum bisection
_dyadic(x::Real, bits::Int = 20) = round(x * 2.0^bits) / 2.0^bits

"""
    shifted_spectrum_bound(setup; optimizer, lo, hi, cap = 100, atol = 1e-4, rtol = 1e-3,
                           margin_tol = 1e-7, maxiter = 40, configure = m -> nothing,
                           verbose = false, smax = 1.0, cache = true) -> NamedTuple

Upper bound on the growth rate of a linear fibre by bisection on β (see the file
header). `setup(m)` declares the states, the (linear) fibre and any passes on the
fresh model `m` and returns `(w = fibre vars, U = ansatz for wᵀU(x)w, on = set)`,
optionally with `capweight` (a polynomial c(x) ≥ 1 for unbounded sets; disables
the Newton steps) and `xdegree` (the certificate degree in the state variables;
default automatic, i.e. the degree of the rows; raise it to let an equality of
higher degree, e.g. a quartic energy, act), `metric_xdegree` and `metric_on` (degree
and set for the metric and cap conditions; default the same as the shifted one;
for a constant metric use 0 and `FreeSet()`). `configure(m)` sets solver attributes. `smax` caps the margin (`nothing`: uncapped).

With `cache = true` the workspace updates the coefficient-matching rows of
−Lie(U) − s|w|² + β·(2U) ≥ 0 directly. With `cache = false` the workspace
uses a separate β-link constraint. Both compile once and `history.cached`
marks probes that reuse the workspace.

Returns `(bound, feasible, beta, margin, model, lo, hi, history)`: `bound` is
β − s/(2C) (or β with a cap weight) for the last feasible β, `model` its solved
model (for `certificate_check`, `value`).
"""
function shifted_spectrum_bound(setup::Function; optimizer, lo::Real, hi::Real, cap::Real = 100,
        atol::Real = 1e-4, rtol::Real = 1e-3, margin_tol::Real = 1e-7, maxiter::Int = 40,
        configure = m -> nothing, verbose::Bool = false, smax = 1.0, cache::Bool = true)
    lo, hi = Float64(lo), Float64(hi)
    history = NamedTuple[]
    best = nothing
    workspace = nothing
    last = nothing
    failpt = Inf          # smallest β whose SDP failed numerically (unknown status)
    nfail = 0
    for it in 1:maxiter
        (best !== nothing && hi - lo <= max(atol, rtol * abs(hi))) && break
        hi - lo <= atol / 4 && break
        # a numerical failure says nothing about feasibility: probe between it and hi next
        a = failpt < hi ? failpt : lo
        β = _dyadic((a + hi) / 2)
        (β <= a || β >= hi) && (β = (a + hi) / 2)
        t0 = time()
        cached = workspace !== nothing
        if !cached
            workspace = shifted_workspace(setup; optimizer, cap, configure, smax, parametric = cache, beta = β)
        end
        res = shifted_feasibility!(workspace, β)
        last = res
        dt = time() - t0
        push!(history, (beta = β, status = res.status, margin = res.margin, seconds = dt, cached = cached))
        verbose && @info "shifted bisection" it β res.status res.margin dt cached
        if !res.solved && res.infeasible_ok
            # stalled, but primal and dual agree on a clearly negative margin: β is infeasible
            lo = min(max(lo, β), hi)
            nfail = 0; failpt = Inf
            continue
        end
        if !res.solved
            nfail += 1
            nfail >= 3 && break
            failpt = β
            continue
        end
        nfail = 0
        failpt = Inf
        if res.margin > margin_tol
            best = (beta = β, margin = res.margin, model = res.model, newton = res.newton)
            hi = res.newton ? β - res.margin / (2cap) : β
            lo = min(lo, hi)
        else
            step = (res.newton && res.margin < 0) ? -res.margin / (2cap) : 0.0
            lo = min(max(lo, β + step), hi)
        end
        GC.gc()
    end
    if best === nothing
        workspace === nothing || _release!(workspace.model)
        return (bound = NaN, feasible = false, beta = NaN, margin = NaN, model = nothing,
                lo = lo, hi = hi, history = history)
    end
    # The workspace holds only the last solver result. Restore the feasible-side
    # parameter so the returned model and certificate agree with the bound.
    if last.beta != best.beta
        last = shifted_feasibility!(workspace, best.beta)
        if !(last.solved && last.margin > margin_tol)
            _release!(workspace.model)
            last = shifted_feasibility(setup, best.beta; optimizer, cap, configure, smax)
        end
        if !(last.solved && last.margin > margin_tol)
            _release!(last.model)
            return (bound = NaN, feasible = false, beta = NaN, margin = NaN, model = nothing,
                    lo = lo, hi = hi, history = history)
        end
        best = (beta = best.beta, margin = last.margin, model = last.model, newton = last.newton)
    end
    bnd = best.newton ? best.beta - best.margin / (2cap) : best.beta
    hi = bnd
    lo = min(lo, hi)
    return (bound = bnd, feasible = true, beta = best.beta, margin = best.margin, model = best.model,
            lo = lo, hi = hi, history = history)
end

"Free the solver-side memory of a model that is no longer needed (MOSEK tasks are native memory)."
_release!(m) = (MOI.empty!(JuMP.backend(m)); GC.gc(); nothing)

"Insert `FreeHomogeneous()` before `GramBasis` in the model's pass list (rows are fibre-quadratic)."
function _ensure_free_homogeneous!(m)
    p = aux(m)
    pl = p.passes === nothing ? default_passes() : collect(AbstractPass, p.passes)
    any(x -> x isa FreeHomogeneous, pl) && return
    i = findfirst(x -> x isa GramBasis, pl)
    i === nothing || insert!(pl, i, FreeHomogeneous())
    p.passes = pl
    return
end

"""
OPTIMAL/ALMOST_OPTIMAL with a (nearly) feasible primal point, or SLOW_PROGRESS with values,
a primal–dual objective gap below 1e-3 (relative) and coefficient residuals below 1e-6
(relative to the largest Gram entry).
"""
function _solved_enough(m)
    st = JuMP.termination_status(m)
    if st in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL)
        return JuMP.primal_status(m) in (MOI.FEASIBLE_POINT, MOI.NEARLY_FEASIBLE_POINT)
    end
    st == MOI.SLOW_PROGRESS && JuMP.has_values(m) || return false
    p, d = JuMP.objective_value(m), JuMP.dual_objective_value(m)
    abs(p - d) <= 1e-3 * (1 + abs(p)) || return false
    return all(c -> c.max_residual <= 1e-6 * max(1.0, c.max_gram), certificate_check(m))
end

"""
    shifted_feasibility(setup, β; optimizer, cap = 100, configure, parametric = false) -> NamedTuple

One feasibility SDP of the shifted-spectrum bisection: maximise the margin s
(see `shifted_spectrum_bound`). Returns `(solved, status, margin, model, newton, infeasible_ok)`.
With `parametric = true` the same model can be updated and solved with `shifted_resolve!`.
"""
function shifted_feasibility(setup::Function, β::Real; optimizer, cap::Real = 100, configure = m -> nothing,
        smax = 1.0, parametric::Bool = false)
    m, s, _, _, newton = _shifted_model(setup, β; optimizer, cap, configure, smax, parametric)
    JuMP.optimize!(m)
    return _shifted_result(m, s, newton)
end

function _shifted_model(setup, β; optimizer, cap, configure, smax, parametric = false)
    m = AuxModel(optimizer)
    JuMP.set_silent(m)
    configure(m)
    spec = setup(m)
    _ensure_free_homogeneous!(m)
    w = spec.w
    U = auxfunction!(m, :U, spec.U)
    qw = KnownPoly(q(w))
    capw = get(spec, :capweight, nothing)
    s = JuMP.@variable(m, base_name = "margin")
    # capping the margin keeps the optimal face full-dimensional at clearly feasible β
    # (maximising s alone pushes U onto the cap and stalls interior-point methods)
    smax === nothing || JuMP.@constraint(m, s <= smax)
    xd = get(spec, :xdegree, nothing)                  # certificate x-degree (rows are w-quadratic)
    D = xd === nothing ? nothing : xd + 2
    mxd = get(spec, :metric_xdegree, xd)               # the same for the metric and cap conditions
    Dm = mxd === nothing ? nothing : mxd + 2
    mon = get(spec, :metric_on, spec.on)
    condition!(m, U - qw >= 0; on = mon, name = "metric", degree = Dm)
    capq = capw === nothing ? exact(cap) * qw : exact(cap) * (KnownPoly(capw) * qw)
    condition!(m, capq - U >= 0; on = mon, name = "cap", degree = Dm)
    product = β === nothing ? auxfunction!(m, :shift_product, spec.U) : nothing
    if parametric
        c = condition!(m, -Lie(U) - s * qw >= 0; on = spec.on, name = "shifted", degree = D,
                       parametric = 2 * U, parameter = β)
        m.ext[:shifted_parametric] = (; c, s, newton = capw === nothing)
    else
        shift = product === nothing ? 2 * exact(β) * U : product
        condition!(m, shift - Lie(U) - s * qw >= 0; on = spec.on, name = "shifted", degree = D)
    end
    JuMP.@objective(m, Max, s)
    return m, s, U, product, capw === nothing
end

function _shifted_result(m, s, newton)
    st = JuMP.termination_status(m)
    solved = _solved_enough(m)
    infeasible_ok = false
    if !solved && st == MOI.SLOW_PROGRESS && JuMP.has_values(m)
        p, d = JuMP.objective_value(m), JuMP.dual_objective_value(m)
        gap = abs(p - d)
        infeasible_ok = gap <= 1e-3 * (1 + abs(p)) && max(p, d) < -10gap
    end
    return (solved = solved, status = st, margin = solved ? JuMP.value(s) : infeasible_ok ? JuMP.objective_value(m) : NaN,
            model = m, newton = newton, infeasible_ok = infeasible_ok)
end


"""
    shifted_workspace(setup; optimizer, cap = 100, configure, smax = 1.0, parametric = false, beta = 0.0)

Compile a shifted-spectrum SDP with an independent ansatz for 2beta*U.
Its coefficients are linked to U by a parameterized linear equality after
compilation. Consequently beta cannot invalidate support, presolve, or Gram
bases, even when a coefficient crosses zero. With `parametric = true` build
the direct coefficient-update workspace instead. `beta` sets the initial parameter.
"""
function shifted_workspace(setup::Function; optimizer, cap::Real = 100, configure = m -> nothing,
        smax = 1.0, parametric::Bool = false, beta::Real = 0.0)
    value = Float64(beta)
    isfinite(value) || throw(ArgumentError("beta must be finite in Float64"))
    m, s, U, product, newton = _shifted_model(setup, parametric ? beta : nothing;
                                             optimizer, cap, configure, smax, parametric)
    cp = compile!(m)
    if product !== nothing
        u = cp.ir.functions[U.f.id].coords
        p = cp.ir.functions[product.f.id].coords
        _lower_shift_parameter!(m, cp, u, p, value)
    end
    return (; model = m, s, newton)
end

function _lower_shift_parameter!(m, cp, u, p, beta)
    # Both ansatze use the same element table. Linking the coordinates in
    # the original basis also works when a pass fixes or eliminates some.
    base = cp.H[p, :]
    slope = -2 * cp.H[u, :]
    n = length(p)
    f = _shift_parameter_function(cp.z, base + beta * slope)
    ci = MOI.add_constraint(JuMP.backend(m), f, MOI.Zeros(n))
    cref = JuMP.ConstraintRef(m, ci, JuMP.VectorShape())
    push!(cp.ir.options[:link_constraints], cref)
    row = LoweredCondition("beta link", n, 0, Int[], Any[], cref)
    m.ext[:shifted_parameter_link] = (; u, p, beta, base, slope, row)
    return nothing
end

function _shift_parameter_function(z, A)
    terms = MOI.VectorAffineTerm{Float64}[]
    rows, cols, vals = findnz(A)
    for (i, j, v) in zip(rows, cols, vals)
        (j == 1 || iszero(v)) && continue
        push!(terms, MOI.VectorAffineTerm(i, MOI.ScalarAffineTerm(v, JuMP.index(z[j-1]))))
    end
    return MOI.VectorAffineFunction(terms, Vector(A[:, 1]))
end

"""
    shifted_feasibility!(workspace, beta)

Update the parameter of a compiled shifted workspace and solve it.
The returned model is the workspace model, so a later update replaces its result.
"""
function shifted_feasibility!(ws, beta::Real)
    value = Float64(beta)
    isfinite(value) || throw(ArgumentError("beta must be finite in Float64"))
    m = ws.model
    link = get(m.ext, :shifted_parameter_link, nothing)
    link === nothing && return merge(shifted_resolve!(m, beta), (; beta))
    f = _shift_parameter_function(compiled(m).z, link.base + value * link.slope)
    MOI.set(JuMP.backend(m), MOI.ConstraintFunction(), JuMP.index(link.row.constraint), f)
    m.ext[:shifted_parameter_link] = merge(link, (; beta = value))
    JuMP.optimize!(m)
    return merge(_shifted_result(m, ws.s, ws.newton), (; beta))
end

"""
    shifted_resolve!(m, beta)

Update the shifted condition of a model built with `parametric = true` and
solve it again. The new solution replaces any result previously held by `m`.
"""
function shifted_resolve!(m, beta::Real)
    data = get(m.ext, :shifted_parametric, nothing)
    data === nothing && throw(ArgumentError("model has no parametric shifted condition"))
    set_condition_parameter!(m, data.c, beta)
    JuMP.optimize!(m)
    return _shifted_result(m, data.s, data.newton)
end
