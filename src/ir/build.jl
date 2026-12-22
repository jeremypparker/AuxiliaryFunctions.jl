# Build the IR from the operator-level problem: exact sparse columns by index
# arithmetic (operator kernels on monomials), never through a generic
# polynomial library.

struct BuildCtx{T,B,K}
    prob::AuxProblem
    dyn::K                                   # compiled dynamics kernel (or nothing)
    tables::Vector{ElementTable{T,B}}
    offsets::Vector{Int}                     # decision offset of each function's elements
    dec::DecisionInfo
    scalar_index::Dict{JuMP.VariableRef,Int}
    kpcache::IdDict{KP,SPoly{T,B}}
    work::MonoWork
end

kp(ctx::BuildCtx{T,B}, p::KP) where {T,B} = get!(() -> convert_poly(SPoly{T,B}, p), ctx.kpcache, p)

_is_one(p::SPoly{T,B}) where {T,B} = length(p) == 1 && isone(get(p.terms, one(PackedMono{B}), zero(T)))

function kernel_for(ctx::BuildCtx{T}, op::LieOp) where {T}
    ctx.dyn === nothing && throw(ArgumentError("Lie used but no dynamics declared (state!)"))
    return LieKernel(ctx.dyn)
end
function kernel_for(ctx::BuildCtx, ::DtOp)
    ctx.prob.tvar == 0 && throw(ArgumentError("∂t used but no time variable declared (time!)"))
    return DtKernel(ctx.prob.tvar)
end
kernel_for(ctx::BuildCtx{T}, op::AtOp) where {T} = SubstKernel{T}(op.var, convert_coeff(T, op.value))

"Linearised expression: constant + scalar terms + (multiplier, operator chain, function) terms."
struct LinTerms{T,B}
    constant::SPoly{T,B}
    scalars::Dict{JuMP.VariableRef,SPoly{T,B}}
    funterms::Vector{Tuple{SPoly{T,B},Vector{Any},Int}}
end
LinTerms{T,B}() where {T,B} = LinTerms{T,B}(SPoly{T,B}(), Dict{JuMP.VariableRef,SPoly{T,B}}(), Tuple{SPoly{T,B},Vector{Any},Int}[])

function _addscalar!(lt::LinTerms{T,B}, v, p::SPoly{T,B}) where {T,B}
    q = get!(() -> SPoly{T,B}(), lt.scalars, v)
    add!(q, p)
    return lt
end

function linearize(ctx::BuildCtx{T,B}, e::AuxAffine) where {T,B}
    lt = LinTerms{T,B}()
    add!(lt.constant, kp(ctx, e.constant))
    for (aff, p) in e.scalars
        pp = kp(ctx, p)
        iszero(aff.constant) || add!(lt.constant, pp, convert_coeff(T, exact(aff.constant)))
        for (v, a) in aff.terms
            iszero(a) && continue
            _addscalar!(lt, v, convert_coeff(T, exact(a)) * pp)
        end
    end
    for (q, node) in e.nodes
        qq = kp(ctx, q)
        if node isa FunNode
            push!(lt.funterms, (qq, Any[], node.f.id))
        elseif node isa OpNode
            inner = linearize(ctx, node.arg)
            k = kernel_for(ctx, node.op)
            applied = apply_lin(ctx, k, is_derivation(node.op), inner)
            _scale_into!(lt, applied, qq)
        else
            linearize_node!(lt, ctx, node, qq)      # extension nodes (e.g. QuadNode, model/quad.jl)
        end
    end
    return lt
end

"Apply an operator kernel to linearised terms, pushing it through known multipliers."
function apply_lin(ctx::BuildCtx{T,B}, k, isder::Bool, lt::LinTerms{T,B}) where {T,B}
    out = LinTerms{T,B}()
    add!(out.constant, apply_op(k, lt.constant, ctx.work))
    for (v, p) in lt.scalars
        _addscalar!(out, v, apply_op(k, p, ctx.work))
    end
    for (q, ops, f) in lt.funterms
        if isder
            dq = apply_op(k, q, ctx.work)          # product rule: D(q·X) = D(q)·X + q·D(X)
            iszero(dq) || push!(out.funterms, (dq, ops, f))
            push!(out.funterms, (q, Any[ops..., k], f))
        else
            sq = apply_op(k, q, ctx.work)          # homomorphism: S(q·X) = S(q)·S(X)
            iszero(sq) || push!(out.funterms, (sq, Any[ops..., k], f))
        end
    end
    return out
end

function _scale_into!(lt::LinTerms{T,B}, src::LinTerms{T,B}, q::SPoly{T,B}) where {T,B}
    one_ = _is_one(q)
    add!(lt.constant, one_ ? src.constant : src.constant * q)
    for (v, p) in src.scalars
        _addscalar!(lt, v, one_ ? p : p * q)
    end
    for (r, ops, f) in src.funterms
        push!(lt.funterms, (one_ ? r : r * q, ops, f))
    end
    return lt
end

_isder(k) = k isa LieKernel || k isa DtKernel

"Column polynomial of element `k` of function table `tab` under an operator chain (memoised atoms)."
function element_column(ctx::BuildCtx{T,B}, tab::ElementTable{T,B}, k::Int, ops::Vector{Any}, memo::Dict) where {T,B}
    el = tab.elements[k]
    if isempty(ops)
        return element_poly(tab, k)
    end
    k1 = ops[1]
    local p::SPoly{T,B}
    if _isder(k1)
        p = SPoly{T,B}()
        for i in eachindex(el)
            da = length(el) == 1 ? apply_op(k1, tab.atoms[el[i]], ctx.work) :
                 get!(() -> apply_op(k1, tab.atoms[el[i]], ctx.work), memo, (objectid(k1), el[i]))
            iszero(da) && continue
            term = da
            for j in eachindex(el)
                j == i && continue
                term = term * tab.atoms[el[j]]
            end
            add!(p, term)
        end
    else
        p = apply_op(k1, element_poly(tab, k), ctx.work)
    end
    for j in 2:length(ops)
        p = apply_op(ops[j], p, ctx.work)
    end
    return p
end

"""
Build exact columns for one condition: (monos, I, J, V) of expr, and for a
parametric condition also (I₁, J₁, V₁) of E₁ on the same row map (else `nothing`).
"""
function build_condition(ctx::BuildCtx{T,B}, cond::AuxCondition, linear_group = nothing) where {T,B}
    rowid = Dict{PackedMono{B},Int}()
    monos = PackedMono{B}[]
    I, J, V = _build_columns!(ctx, cond.spec.expr, rowid, monos, linear_group, cond.name)
    par = cond.parametric === nothing ? nothing : _build_columns!(ctx, cond.parametric, rowid, monos, linear_group, cond.name)
    return monos, I, J, V, par
end

"Exact (row, decision, coefficient) triplets of an affine expression; rows through the shared `rowid`/`monos`."
function _build_columns!(ctx::BuildCtx{T,B}, expr::AuxAffine, rowid::Dict{PackedMono{B},Int}, monos::Vector{PackedMono{B}},
        linear_group = nothing, name = "") where {T,B}
    lt = linearize(ctx, expr)
    if linear_group !== nothing
        for k in linear_group.generators
            A = linear_group.matrices[k]
            g = MonoSubstitution(A, SPoly{T,B})
            for (p, ops, _) in lt.funterms
                act(g, p) == p ||
                    throw(ArgumentError("linear symmetry does not preserve a known function multiplier in condition $name"))
                for op in ops
                    op isa SubstKernel && !_fixes_coordinate(A, op.var) &&
                        throw(ArgumentError("linear symmetry does not commute with at() on a moved variable in condition $name"))
                end
            end
        end
    end
    I = Int[]; J = Int[]; V = T[]
    function emit!(col::Int, p::SPoly{T,B})
        for (m, c) in p.terms
            r = get!(rowid, m) do
                push!(monos, m)
                length(monos)
            end
            push!(I, r); push!(J, col); push!(V, c)
        end
    end
    emit!(1, lt.constant)
    for (v, p) in lt.scalars
        idx = get!(ctx.scalar_index, v) do
            push_decision!(ctx.dec, :scalar, v, 0, 0)
        end
        emit!(idx, p)
    end
    # group function terms by function, then stream elements
    byf = Dict{Int,Vector{Tuple{SPoly{T,B},Vector{Any}}}}()
    for (q, ops, f) in lt.funterms
        push!(get!(() -> Tuple{SPoly{T,B},Vector{Any}}[], byf, f), (q, ops))
    end
    for f in sort!(collect(keys(byf)))
        tab = ctx.tables[f]
        terms = byf[f]
        memo = Dict{Any,SPoly{T,B}}()
        for k in eachindex(tab.elements)
            acc = SPoly{T,B}()
            for (q, ops) in terms
                col = element_column(ctx, tab, k, ops, memo)
                iszero(col) && continue
                add!(acc, _is_one(q) ? col : col * q)
            end
            emit!(ctx.offsets[f] + k, acc)
        end
    end
    return I, J, V
end

"""
Symmetrise an element table: replace each element by its Reynolds image under
the declared signed-permutation group, deduplicated. Factored elements keep
their factorisation when at most one factor is non-invariant and monomial.
"""
function symmetrize_table(tab::ElementTable{T,B}, gens::Vector{SignedPerm}, cache::OrbitCache{B}) where {T,B}
    isempty(gens) && return tab
    inv_atom = [all(g -> is_invariant(g, a), gens) for a in tab.atoms]
    atoms = copy(tab.atoms)
    aindex = Dict{SPoly{T,B},Int}(a => i for (i, a) in enumerate(atoms))
    newatom!(p) = get!(aindex, p) do
        push!(atoms, p)
        length(atoms)
    end
    seen = Set{Any}()
    els = Vector{Vector{Int}}()
    for el in tab.elements
        noninv = [a for a in el if !inv_atom[a]]
        if isempty(noninv)
            key = (:el, sort(el))
            key in seen && continue
            push!(seen, key); push!(els, el)
        elseif length(noninv) == 1 && length(tab.atoms[noninv[1]]) == 1
            a = noninv[1]
            m = first(keys(tab.atoms[a].terms))
            id, _ = orbit_of!(cache, gens, m)
            orb, ok = cache.orbits[id]
            ok || continue
            rest = sort([b for b in el if b != a])
            key = (:orb, rest, id)
            key in seen && continue
            push!(seen, key)
            osum = SPoly{T,B}()
            for (mm, s) in orb
                addto!(osum.terms, mm, s == 1 ? one(T) : -one(T))
            end
            push!(els, vcat(rest, newatom!(osum)))
        else
            p = element_poly(tab, findfirst(==(el), tab.elements))
            r = reynolds(gens, p, cache)
            iszero(r) && continue
            # normalise by the coefficient of the smallest monomial
            lead = minimum(keys(r.terms))
            r = inv(r[lead]) * r
            key = (:poly, r)
            key in seen && continue
            push!(seen, key)
            push!(els, [newatom!(r)])
        end
    end
    return ElementTable{T,B}(atoms, els)
end

function symmetrize_table(tab::ElementTable{T,B}, R::LinearReynolds{T,B}) where {T,B}
    atoms = SPoly{T,B}[]
    pivots = Dict{PackedMono{B},SPoly{T,B}}()
    for k in eachindex(tab.elements)
        p = reynolds(R, element_poly(tab, k))
        polynomial_pivot!(pivots, p) === nothing || push!(atoms, p)
    end
    return ElementTable{T,B}(atoms, [[i] for i in eachindex(atoms)])
end

"Even ceiling."
_evenceil(d) = 2 * cld(max(d, 0), 2)

"Estimated maximum monomial degree over the whole compiled problem."
function estimate_degree(p::AuxProblem)
    dyndeg = p.dynamics === nothing ? 1 : degree(lie_dynamics(p))
    dmax = 0
    for c in p.conditions
        de = expr_degree(c.spec.expr, dyndeg)
        c.parametric === nothing || (de = max(de, expr_degree(c.parametric, dyndeg)))
        g, h = set_generators(c.set, p.tvar)
        dg = maximum(degree, vcat(g, h); init = 0)
        D = c.degree === nothing ? _evenceil(max(de, dg)) : c.degree
        dmax = max(dmax, D, de)
    end
    for f in p.functions
        dmax = max(dmax, ansatz_degree(f.ansatz))
    end
    return dmax + fibre_degree_slack(p)
end

function choose_width(p::AuxProblem)
    nv = length(p.vars)
    d = estimate_degree(p)
    d <= 8 && nv <= 65535 && return 16
    d <= 16 && nv <= 255 && return 8
    d <= 32 && nv <= 15 && return 4
    throw(ArgumentError("problem needs degree $d with $nv variables: beyond packed-monomial capacity"))
end

"""
    build_ir(prob, T, B) -> ProblemIR{T,B}

Compile the operator-level problem into exact sparse affine maps.
"""
function build_ir(prob::AuxProblem, ::Type{T}, ::Type{PackedMono{B}};
        top_kernel::Bool = get(prob.options, :top_kernel, true)) where {T,B}
    dyn = prob.dynamics === nothing ? nothing : to_kernel(lie_dynamics(prob), T, PackedMono{B})   # + fibres
    cache = OrbitCache{B}()
    orbit_mode = uses_orbit_rows(prob)
    linear_mode = has_linear_action(prob.symmetries)
    signed = linear_mode ? SignedPerm[] : SignedPerm[prob.symmetries...]
    G = orbit_mode ? SymGroup(signed; nvars = length(prob.vars)) : nothing
    LG = linear_mode ? LinearGroup(prob.symmetries; nvars = length(prob.vars)) : nothing
    projection = linear_mode ? LinearReynolds(LG, SPoly{T,B}) : nothing
    if linear_mode && prob.tvar != 0
        all(A -> _fixes_coordinate(A, prob.tvar), LG.matrices) ||
            throw(ArgumentError("linear symmetry must fix the time variable and act independently of time"))
    end
    if linear_mode && dyn !== nothing
        equivariant(dyn, LG, T, PackedMono{B}) ||
            throw(ArgumentError("declared linear symmetry is not a symmetry of the extended dynamics (equivariance fails); include the action on any moving fibre variables"))
    end
    if orbit_mode && dyn !== nothing
        equivariant(dyn, G, T, PackedMono{B}) ||
            throw(ArgumentError("declared symmetry is not a symmetry of the dynamics (equivariance fails)"))
    end
    dec = DecisionInfo()
    seeds = SeedTable{T,B}[]
    tables = ElementTable{T,B}[]
    offsets = Int[]
    funs = FunctionIR{T,B}[]
    ctx = BuildCtx{T,B,typeof(dyn)}(prob, dyn, tables, offsets, dec, Dict{JuMP.VariableRef,Int}(),
        IdDict{KP,SPoly{T,B}}(), MonoWork())
    kt = time_ns()
    reduced = Dict{Int,ElementTable{T,B}}()
    kernels = NamedTuple[]
    reason = "disabled"
    if top_kernel
        eligible = T <: Rational && !linear_mode
        top_group = G
        if eligible && !isempty(signed) && !orbit_mode && dyn !== nothing
            top_group = SymGroup(signed; nvars = length(prob.vars))
            eligible = equivariant(dyn, top_group, T, PackedMono{B})
        end
        if eligible && !isempty(signed)
            eligible = all(g -> all(edge -> (first(edge) <= prob.nstates) == (last(edge) <= prob.nstates),
                action_edges(g)), signed)
        end
        reduced, kernels, reason = _top_tables(ctx, top_group, eligible)
    end
    kernel_seconds = (time_ns() - kt) / 1e9
    for f in prob.functions
        tab = get!(() -> ansatz_elements(f.ansatz, T, PackedMono{B}, prob.interval), reduced, f.id)
        if orbit_mode
            tab, st = symmetrize_table_orbit(tab, G)
            push!(seeds, st)
        elseif linear_mode
            tab = symmetrize_table(tab, projection)
        else
            tab = symmetrize_table(tab, signed, cache)
        end
        push!(tables, tab)
        push!(offsets, length(dec))           # element k ↦ decision offset + k
        first_ = length(dec) + 1
        for k in eachindex(tab.elements)
            push_decision!(dec, :aux, nothing, f.id, k)
        end
        push!(funs, FunctionIR{T,B}(f.name, tab, first_:length(dec)))
    end
    empty!(reduced)
    conds = ConditionIR{T,B}[]
    if orbit_mode
        built = [build_condition_orbit(ctx, c, G, seeds) for c in prob.conditions]
        N = length(dec)
        for (c, (monos, cols, par)) in zip(prob.conditions, built)
            C = _assemble_csc(cols, length(monos), N)
            g, h = set_generators(c.set, prob.tvar)
            loc = [kp(ctx, x.p) for x in g]; eqs = [kp(ctx, x.p) for x in h]
            foreach(q -> _check_invariant(G, q, "the set of condition $(c.name)"), vcat(loc, eqs))
            info = Dict{Symbol,Any}(:orbit_rows => true, :orbit_group => G, :orbit_gens => signed)
            par === nothing || _add_parameter!(info, c, _assemble_csc(par, length(monos), N))
            # A aliases C until the first reparametrisation (passes never mutate A or C in place)
            push!(conds, ConditionIR{T,B}(c.name, c.spec.sense, monos, C, C, loc, eqs,
                c.degree === nothing ? 0 : c.degree, GramBlock{B}[], Vector{PackedMono{B}}[], info))
        end
    else
        built = [build_condition(ctx, c, LG) for c in prob.conditions]
        N = length(dec)
        for (c, (monos, I, J, V, par)) in zip(prob.conditions, built)
            C = sparse(I, J, V, length(monos), N)
            dropzeros!(C)
            info = Dict{Symbol,Any}()
            par === nothing || _add_parameter!(info, c, dropzeros!(sparse(par..., length(monos), N)))
            g, h = set_generators(c.set, prob.tvar)
            push!(conds, ConditionIR{T,B}(c.name, c.spec.sense, monos, C, copy(C),
                [kp(ctx, x.p) for x in g], [kp(ctx, x.p) for x in h],
                c.degree === nothing ? 0 : c.degree, GramBlock{B}[], Vector{PackedMono{B}}[], info))
        end
    end
    H = sparse(1:N, 1:N, ones(T, N), N, N)
    ir = ProblemIR{T,B}(length(prob.vars), prob.nstates, prob.tvar, [v.name for v in prob.vars],
        dec, H, conds, funs, copy(prob.symmetries), PassRecord[], Dict{Symbol,Any}(:dynamics => prob.dynamics,
            :interval => prob.interval, :linear_group => LG, :linear_projection => projection,
            :forced_zeros => copy(get(prob.options, :forced_zeros, Any[])),
            :gram_scales => get(prob.options, :gram_scales, nothing)))
    after = N - 1
    before = after + sum(k -> k.rank, kernels; init = 0)
    status = !top_kernel ? :disabled : isempty(kernels) ? :skipped : :certified
    ir.options[:top_kernel] = (; status, before, after, kernels, seconds = kernel_seconds, reason)
    summary = status == :certified ? "$before → $after decisions (exact)" : "$status ($reason)"
    log!(ir, "TopKernel", kernel_seconds, summary; ir.options[:top_kernel]...)
    return ir
end

"Keep the slope columns on the same row and decision maps as the base expression."
function _add_parameter!(info, c, slope)
    info[:param_C] = slope
    info[:param_A] = slope
    info[:param_theta] = c.theta
    return
end
