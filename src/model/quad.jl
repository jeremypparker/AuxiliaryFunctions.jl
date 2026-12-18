# quad(a, Q), Parameter × decision expressions, and the Gram margin.
#
#   quad(a, Q) = aᵀQa for a vector `a` of *known* expressions (known polynomials,
#   or operators applied to them, e.g. Lie.(w)) and a matrix Q of JuMP scalars
#   (typically a PSD variable). It is linear in Q: Σ_ij Q_ij·a_i a_j, so in the
#   IR each entry of Q is an ordinary scalar decision with an exact column.
#
#   β * e with β a JuMP `Parameter`: every decision entering e is replaced by a
#   fresh JuMP variable u with the linear *coupling* u − β·v = 0 (a plain JuMP
#   constraint). The IR therefore stays β-free and exact (Cancellation,
#   ForcedZeros, … are valid for every β), and changing β only changes the
#   coupling coefficients (`set_parameter_value`; refreshed in the optimize
#   hook) — the model is never rebuilt (design pass 6).
#
#   gram_margin!(m) adds a scalar t with every Gram block X = Y + t·I, Y ⪰ 0:
#   maximising t is the margin problem used by `minimize_parameter!`.

"aᵀQa node: `a` known expressions, `Q` JuMP affine entries."
struct QuadNode <: AuxNode
    a::Vector{AuxAffine}
    Q::Matrix{JuMPAff}
end

_aff(x::JuMP.AbstractJuMPScalar) = convert(JuMPAff, x)
_aff(x::Number) = JuMPAff(Float64(x))

"""
    quad(a, Q) -> AuxAffine

The quadratic form aᵀQa for a vector of known expressions `a` (known
polynomials, or `Lie`/`∂t`/`at` applied to known polynomials) and a square
matrix `Q` of JuMP scalars (e.g. `@variable(m, Q[1:r, 1:r], PSD)`).
"""
function quad(a::AbstractVector, Q::AbstractMatrix)
    r = length(a)
    size(Q) == (r, r) || throw(DimensionMismatch("quad: a has length $r, Q has size $(size(Q))"))
    aa = AuxAffine[affine(x) for x in a]
    for x in aa
        _has_decisions(x) && throw(ArgumentError("quad(a, Q): `a` must be known (no decisions)"))
    end
    Qa = JuMPAff[_aff(Q[i, j]) for i in 1:r, j in 1:r]
    return AuxAffine(KP(), Tuple{JuMPAff,KP}[], Tuple{KP,AuxNode}[(KP(one(QQ)), QuadNode(aa, Qa))])
end

_has_decisions(e::AuxAffine) = !isempty(e.scalars) || any(n -> _has_decisions(n[2]), e.nodes)
_has_decisions(::FunNode) = true
_has_decisions(n::OpNode) = _has_decisions(n.arg)
_has_decisions(::QuadNode) = true

node_degree(n::QuadNode, dyndeg) = 2 * maximum(x -> expr_degree(x, dyndeg), n.a; init = 0)

"Linearise a QuadNode (called from `linearize` in ir/build.jl)."
function linearize_node!(lt::LinTerms{T,B}, ctx::BuildCtx{T,B}, n::QuadNode, qq::SPoly{T,B}) where {T,B}
    gs = SPoly{T,B}[]
    for x in n.a
        l = linearize(ctx, x)
        (isempty(l.scalars) && isempty(l.funterms)) || throw(ArgumentError("quad(a, Q): `a` must be known"))
        push!(gs, l.constant)
    end
    # qq multiplies the whole form: put it on one factor only
    gq = _is_one(qq) ? gs : [g * qq for g in gs]
    r = length(gs)
    for i in 1:r, j in i:r
        prod = gq[i] * gs[j]
        iszero(prod) && continue
        for aff in (i == j ? (n.Q[i, i],) : (n.Q[i, j], n.Q[j, i]))
            iszero(aff.constant) || add!(lt.constant, prod, convert_coeff(T, exact(aff.constant)))
            for (v, a) in aff.terms
                iszero(a) && continue
                _addscalar!(lt, v, convert_coeff(T, exact(a)) * prod)
            end
        end
    end
    return lt
end

# ---------------------------------------------------------------- bilinear couplings

"""
A coupling U = β·Q created by `β * expr`: `U[i,j] − β·Q[i,j] = 0` (i ≤ j) as
JuMP constraints whose coefficients follow the parameter value. `monotone`
records the syntactic proof of monotonicity in β (β multiplies a Gram form
aᵀQa with Q constrained PSD and a positive constant weight).
"""
struct BilinearCoupling
    param::JuMP.VariableRef
    Q::Matrix{JuMPAff}
    U::Matrix{JuMP.VariableRef}
    cons::Matrix{Any}
    monotone::Bool
    scale::Float64        # U = (β/scale)·Q and the condition sees scale·U (keeps the coupling rows O(1))
end

bilinear_couplings(m) = get!(() -> BilinearCoupling[], aux(m).options, :bilinear)::Vector{BilinearCoupling}

"Is every variable of Q covered by one PSD-cone constraint (variables or constraint form)?"
function _is_psd_matrix(model, Q::Matrix{JuMPAff})
    vars = Set{JuMP.VariableRef}()
    for q in Q
        (isempty(q.terms) && iszero(q.constant)) && continue
        (length(q.terms) == 1 && iszero(q.constant) && isone(first(values(q.terms)))) || return false
        push!(vars, first(keys(q.terms)))
    end
    for S in (MOI.PositiveSemidefiniteConeTriangle, MOI.PositiveSemidefiniteConeSquare)
        for c in JuMP.all_constraints(model, Vector{JuMP.VariableRef}, S)
            f = JuMP.constraint_object(c).func
            issubset(vars, Set(f)) && return true
        end
    end
    return false
end

function _coupled(model, β::JuMP.VariableRef, Q::Matrix{JuMPAff}, monotone::Bool)
    r = size(Q, 1)
    βv = JuMP.parameter_value(β)
    scale = βv > 0 ? 2.0^round(log2(βv)) : 1.0
    U = Matrix{JuMP.VariableRef}(undef, r, r)
    cons = Matrix{Any}(nothing, r, r)
    for i in 1:r, j in i:r
        u = JuMP.@variable(model, base_name = "βQ[$i,$j]")
        U[i, j] = u; U[j, i] = u
        cons[i, j] = JuMP.@constraint(model, u - (βv / scale) * Q[i, j] == 0)
    end
    c = BilinearCoupling(β, Q, U, cons, monotone, scale)
    push!(bilinear_couplings(model), c)
    return c
end

function _times_param(β::JuMP.VariableRef, e::AuxAffine)
    JuMP.is_parameter(β) || throw(ArgumentError("only a JuMP Parameter may multiply a decision expression (got $β)"))
    model = JuMP.owner_model(β)
    sc = Tuple{JuMPAff,KP}[]
    iszero(e.constant) || push!(sc, (_aff(β), e.constant))
    for (aff, p) in e.scalars
        isempty(aff.terms) || throw(ArgumentError("β * (scalar decision): wrap the scalar term as quad or use a coupled variable"))
        push!(sc, (JuMPAff(0.0, β => aff.constant), p))
    end
    nd = Tuple{KP,AuxNode}[]
    for (q, n) in e.nodes
        if n isa QuadNode
            pos = length(q) == 1 && isconstant(first(keys(q.terms))) && first(values(q.terms)) > 0
            c = _coupled(model, β, n.Q, pos && _is_psd_matrix(model, n.Q))
            push!(nd, (q, QuadNode(n.a, JuMPAff[c.scale * _aff(u) for u in c.U])))
        elseif _has_decisions(n)
            throw(ArgumentError("β multiplying a function-valued decision is not supported; use quad(a, Q)"))
        else
            throw(ArgumentError("β * (operator on a known polynomial): expand the known polynomial first"))
        end
    end
    return AuxAffine(KP(), sc, nd)
end

Base.:*(β::JuMP.VariableRef, e::AuxExpr) = _times_param(β, affine(e))
Base.:*(e::AuxExpr, β::JuMP.VariableRef) = _times_param(β, affine(e))

"Write the current parameter values into the coupling constraints (no rebuild)."
function refresh_bilinear!(m)
    haskey(aux(m).options, :bilinear) || return
    E = get(aux(m).options, :elimination, nothing)
    E === nothing || _refresh_elimination!(m, E)
    for (ci, c) in enumerate(bilinear_couplings(m))
        get(aux(m).options, Symbol(:eliminated_, ci), false) && continue
        βv = JuMP.parameter_value(c.param) / c.scale
        r = size(c.Q, 1)
        for i in 1:r, j in i:r
            con = c.cons[i, j]
            q = c.Q[i, j]
            for (v, a) in q.terms
                JuMP.set_normalized_coefficient(con, v, -βv * a)
            end
            JuMP.set_normalized_rhs(con, βv * q.constant)
        end
    end
    return
end

# ---------------------------------------------------------------- Gram margin

"""
    gram_margin!(m; cap = nothing, normalize = false) -> t

Add a scalar t such that every Gram block of every condition is X = Y + t·I with
Y ⪰ 0 (t may be negative). Maximise t for the margin problem; `cap` bounds it.
`normalize = true` adds Σ_b tr X_b = Σ_b dim X_b (the Gram matrices have average
eigenvalue 1, so t ≤ 1 is a relative margin and needs no other normalisation of a
homogeneous problem).
"""
function gram_margin!(m; cap = nothing, normalize::Bool = false)
    p = aux(m)
    _check_open(p)
    haskey(p.options, :margin) && return p.options[:margin]
    t = JuMP.@variable(m, base_name = "margin")
    cap === nothing || JuMP.@constraint(m, t <= cap)
    p.options[:margin] = t
    p.options[:margin_normalize] = normalize
    return t
end

"Hooks run by `compile!` after lowering."
function post_lower!(m, ir, lowered)
    # user PSD faces act on user variables: applied once, kept across re-lowering (`relower!`)
    if !get(ir.options, :param_faces_applied, false)
        apply_param_faces!(m, ir)
        ir.options[:param_faces_applied] = true
    end
    p = aux(m)
    plc = ir.options[:post_lower_constraints] = Any[]     # deleted by `unlower!`
    t = margin_variable(p)
    if t !== nothing && get(p.options, :margin_normalize, false)
        tr_ = JuMP.AffExpr(0.0)
        n = 0
        for c in lowered, X in c.grams
            if X isa JuMP.VariableRef
                JuMP.add_to_expression!(tr_, X); n += 1
            else
                for i in axes(X, 1)
                    JuMP.add_to_expression!(tr_, real(X[i, i])); n += 1
                end
            end
        end
        n > 0 && push!(plc, JuMP.@constraint(m, tr_ + n * t == n))
    end
    return
end
margin_variable(p::AuxProblem) = get(p.options, :margin, nothing)

# ---------------------------------------------------------------- lowering: β in the row coefficients
#
# Coupling rows u − (β/s)·Q = 0 as separate constraints stall MOSEK on the period
# problem. When a coupled decision u is its own reduced decision (H row of u is
# h·e_j and column j of H is used by u only), lowering substitutes it instead:
#   z_j = (β/(s·h))·H_Q·[1; z],   A ← A_base + (β/s)·A_par,
#   A_par = Σ_u A[:, j_u]·(1/h_u)·H_{Q(u)}.
# The IR stays β-free and exact; only the coefficients of the lowered rows depend
# on β, and `refresh_bilinear!` updates them in place (MOI.MultirowChange /
# VectorConstantChange) — no rebuild. Couplings that cannot be eliminated keep
# their constraints.

mutable struct BilinearElimination{T}
    cols::Vector{Int}                       # reduced columns j (of [1; z]) of eliminated u's
    inv_h::Vector{T}
    HQ::SparseMatrixCSC{T,Int}              # |cols| × (1+nz): rows H_Q for each eliminated u
    coupling::Vector{Int}                   # coupling index for each eliminated column
    coeff::Vector{Rational{BigInt}}         # β/s per coupling at lowering time
    rows::Vector{Any}                       # per condition: refresh data
end

function _bilinear_elimination!(model, ir::ProblemIR{T}) where {T}
    haskey(model.ext, :aux) || return nothing
    cs = get(aux(model).options, :bilinear, BilinearCoupling[])
    isempty(cs) && return nothing
    decidx = Dict{JuMP.VariableRef,Int}()
    for (i, v) in enumerate(ir.dec.jumpvar)
        v === nothing || (decidx[v] = i)
    end
    H = ir.H
    Ht = sparse(transpose(H))
    nz1 = size(H, 2)
    cols = Int[]; invh = T[]; cpl = Int[]
    HI = Int[]; HJ = Int[]; HV = T[]
    for (ci, c) in enumerate(cs)
        entries = Tuple{Int,T,SparseVector{T,Int}}[]
        ok = true
        r = size(c.Q, 1)
        for i in 1:r, j in i:r
            u = c.U[i, j]
            du = get(decidx, u, 0)
            du == 0 && continue                       # u not used by any condition
            rng = nzrange(Ht, du)
            if length(rng) != 1 || rowvals(Ht)[rng[1]] == 1 || length(nzrange(H, rowvals(Ht)[rng[1]])) != 1
                ok = false; break
            end
            jj = rowvals(Ht)[rng[1]]; h = nonzeros(Ht)[rng[1]]
            q = c.Q[i, j]
            hq = spzeros(T, nz1)
            iszero(q.constant) || (hq[1] += convert(T, exact(q.constant)))
            for (v, a) in q.terms
                dv = get(decidx, v, 0)
                if dv == 0
                    ok = false; break
                end
                for k in nzrange(Ht, dv)
                    hq[rowvals(Ht)[k]] += convert(T, exact(a)) * nonzeros(Ht)[k]
                end
            end
            ok || break
            push!(entries, (jj, h, hq))
        end
        ok || continue
        for (jj, h, hq) in entries
            push!(cols, jj); push!(invh, inv(h)); push!(cpl, ci)
            k = length(cols)
            for (p, v) in zip(findnz(hq)...)
                push!(HI, k); push!(HJ, p); push!(HV, v)
            end
        end
        # the coupling is now carried by the row coefficients
        for con in c.cons
            (con === nothing || !JuMP.is_valid(model, con)) || JuMP.delete(model, con)   # re-lowering: already gone
        end
        aux(model).options[Symbol(:eliminated_, ci)] = true
    end
    isempty(cols) && return nothing
    coeff = [exact(JuMP.parameter_value(c.param)) / exact(c.scale) for c in cs]
    E = BilinearElimination{T}(cols, invh, sparse(HI, HJ, HV, length(cols), nz1), cpl, coeff, Any[])
    aux(model).options[:elimination] = E
    return E
end

_param_split(::Nothing, c::ConditionIR) = (c.A, nothing)
function _param_split(E::BilinearElimination{T}, c::ConditionIR) where {T}
    A = c.A
    any(j -> !isempty(nzrange(A, j)), E.cols) || return (A, nothing)
    TB = Rational{BigInt}
    # A_par split by coupling (each has its own β/s)
    Ab = convert(SparseMatrixCSC{TB,Int}, A)
    Ab[:, E.cols] .= 0
    dropzeros!(Ab)
    pars = Dict{Int,SparseMatrixCSC{TB,Int}}()
    for ci in unique(E.coupling)
        sel = findall(==(ci), E.coupling)
        Asel = convert(SparseMatrixCSC{TB,Int}, A[:, E.cols[sel]])
        P = Asel * sparse(Diagonal(TB.(E.inv_h[sel]))) * convert(SparseMatrixCSC{TB,Int}, E.HQ[sel, :])
        pars[ci] = dropzeros!(P)
    end
    Aeff = copy(Ab)
    for (ci, P) in pars
        Aeff = Aeff + E.coeff[ci] * P
    end
    return dropzeros!(Aeff), (base = Ab, pars = pars)
end

function _record_param_rows!(model, E::BilinearElimination, c::ConditionIR, Apar, rowid, kept, zidx, cref,
        rowscale::AbstractVector{Float64} = ones(length(kept)); dropped = Int[], drec = nothing)
    # parameter parts of dropped rows, for their replay at the current parameter values
    if drec !== nothing
        dpos = Dict(r => i for (i, r) in enumerate(dropped))
        dposof(r) = (m = c.monos[r]; ri = get(rowid, m, 0); ri == 0 ? 0 : get(dpos, ri, 0))
        for (ci, P) in Apar.pars, j in 1:size(P, 2), k in nzrange(P, j)
            o = dposof(rowvals(P)[k]); o == 0 && continue
            ent = get!(() -> Dict{Int,Any}(), drec.param, o)
            if !haskey(ent, j)
                b = 0.0
                B = Apar.base
                for kb in nzrange(B, j)
                    rowvals(B)[kb] == rowvals(P)[k] && (b = Float64(nonzeros(B)[kb]))
                end
                ent[j] = (var = j == 1 ? nothing : zidx[j-1], base = b, pars = Tuple{Int,Float64}[])
            end
            push!(ent[j].pars, (ci, Float64(nonzeros(P)[k])))
        end
    end
    cref === nothing && return
    keptpos = Dict(r => i for (i, r) in enumerate(kept))
    pos(r) = (m = c.monos[r]; ri = get(rowid, m, 0); ri == 0 ? 0 : get(keptpos, ri, 0))
    # columns touched by any parameter part
    touched = Set{Int}()
    for (_, P) in Apar.pars, j in 1:size(P, 2)
        isempty(nzrange(P, j)) || push!(touched, j)
    end
    entries = Dict{Int,Any}()
    missing_rows = 0
    for j in touched
        rowsj = Dict{Int,Tuple{Float64,Vector{Tuple{Int,Float64}}}}()   # out row => (base, [(coupling, par)])
        B = Apar.base
        for k in nzrange(B, j)
            r = rowvals(B)[k]; o = pos(r)
            o == 0 && continue
            rowsj[o] = (rowscale[o] * Float64(nonzeros(B)[k]), Tuple{Int,Float64}[])
        end
        for (ci, P) in Apar.pars, k in nzrange(P, j)
            r = rowvals(P)[k]; o = pos(r)
            if o == 0
                missing_rows += 1
                continue
            end
            b, l = get(rowsj, o, (0.0, Tuple{Int,Float64}[]))
            push!(l, (ci, rowscale[o] * Float64(nonzeros(P)[k])))   # lowered rows are equilibrated
            rowsj[o] = (b, l)
        end
        entries[j] = rowsj
    end
    # coefficients on rows dropped as exactly dependent (forced-zero functionals are dependencies for every β)
    c.info[:param_rows_dropped] = missing_rows
    push!(E.rows, (cref = cref, entries = entries, zidx = zidx, nrows = length(kept)))
    return
end

function _refresh_elimination!(m, E::BilinearElimination)
    cs = bilinear_couplings(m)
    coeff = [Float64(JuMP.parameter_value(c.param)) / c.scale for c in cs]
    backend = JuMP.backend(m)
    for R in E.rows
        ci = JuMP.index(R.cref)
        consts = nothing
        for (j, rowsj) in R.entries
            vals = [(o - 1, b + sum((coeff[k] * p for (k, p) in l); init = 0.0)) for (o, (b, l)) in rowsj]
            if j == 1
                f = MOI.get(backend, MOI.ConstraintFunction(), ci)
                consts = copy(f.constants)
                for (o0, v) in vals
                    consts[o0+1] = v
                end
            else
                MOI.modify(backend, ci, MOI.MultirowChange(R.zidx[j-1], [(Int64(o0 + 1), v) for (o0, v) in vals]))
            end
        end
        consts === nothing || MOI.modify(backend, ci, MOI.VectorConstantChange(consts))
    end
    return
end
