# Native lowering: the reduced IR becomes plain MOI through JuMP —
# reduced decisions as free variables, Gram blocks as PSD-cone variables, and
# one VectorAffineFunction-in-Zeros per condition (coefficient matching), with
# exactly dependent rows removed. Exact data are rounded to Float64 once here.

# Each entry is (output row, intercept, slope) in equilibrated solver coordinates.
const ParamCoefficient = Tuple{Int,Float64,Float64}

struct ParamRows
    byvar::Vector{Pair{MOI.VariableIndex,Vector{ParamCoefficient}}}
    constants::Vector{ParamCoefficient}
    consts::Vector{Float64}
end

struct LoweredCondition
    name::String
    nrows::Int
    ndropped::Int
    blocks::Vector{Int}
    grams::Vector{Any}                    # Symmetric{VariableRef} / VariableRef per block
    constraint::Any                       # JuMP ConstraintRef (or nothing)
    dropped::Any                          # rows dropped as mod-p dependent, kept for replay (`replay_dropped`)
    row_scales::Union{Nothing,Vector{Float64}} # equilibration factors for the kept rows
    param::Union{Nothing,ParamRows}
end
LoweredCondition(name, nrows, ndropped, blocks, grams, constraint) =
    LoweredCondition(name, nrows, ndropped, blocks, grams, constraint, nothing, nothing, nothing)

mutable struct CompiledProblem
    ir::Any                               # ProblemIR
    z::Vector{JuMP.AbstractJuMPScalar}    # reduced decisions (z₁ ≡ 1 omitted)
    H::SparseMatrixCSC{Float64,Int}       # Float64 lift d = H [1; z]
    conditions::Vector{LoweredCondition}
    build_seconds::Float64
    lower_seconds::Float64
    coefftype::Type
end

_f64(x) = Float64(x)

function _psd_block(model, d::Int)
    if d == 1
        return JuMP.@variable(model, lower_bound = 0.0)
    end
    return JuMP.@variable(model, [1:d, 1:d], PSD)
end
_gram_entry(Q::JuMP.VariableRef, a, b) = Q
_gram_entry(Q, a, b) = Q[a, b]

function lower!(model::JuMP.Model, ir::ProblemIR{T,B}) where {T,B}
    t0 = time_ns()
    margin_var = haskey(model.ext, :aux) ? margin_variable(aux(model)) : nothing
    H = ir.H
    N, nz1 = size(H)
    nz = nz1 - 1
    Hf = SparseMatrixCSC{Float64,Int}(H.m, H.n, copy(H.colptr), copy(H.rowval), _f64.(H.nzval))
    Ht = sparse(transpose(H))
    # ---- reduced decision variables: reuse a user's JuMP scalar when the lift is the identity on it
    z = Vector{JuMP.AbstractJuMPScalar}(undef, nz)
    assigned = falses(nz)
    reused_scalar = falses(N)
    for i in 1:N
        ir.dec.kind[i] == :scalar || continue
        rng = nzrange(Ht, i)                      # nonzeros of row i of H
        if length(rng) == 1
            j = rowvals(Ht)[rng[1]]
            v = nonzeros(Ht)[rng[1]]
            if j >= 2 && isone(v) && !assigned[j-1] && length(nzrange(H, j)) == 1
                z[j-1] = ir.dec.jumpvar[i]
                assigned[j-1] = true
                reused_scalar[i] = true
            end
        end
    end
    for j in 1:nz
        assigned[j] && continue
        z[j] = JuMP.@variable(model, base_name = "z$j")
    end
    # link the remaining user scalars: s_i = H[i,1] + Σ_j H[i,j+1] z_j
    links = Any[]
    for i in 1:N
        (ir.dec.kind[i] == :scalar && !reused_scalar[i]) || continue
        expr = JuMP.AffExpr(0.0)
        for k in nzrange(Ht, i)
            j = rowvals(Ht)[k]; v = _f64(nonzeros(Ht)[k])
            if j == 1
                JuMP.add_to_expression!(expr, v)
            else
                JuMP.add_to_expression!(expr, v, z[j-1])
            end
        end
        push!(links, JuMP.@constraint(model, ir.dec.jumpvar[i] == expr))
    end
    ir.options[:link_constraints] = links
    mvars = JuMP.VariableRef[]
    ir.options[:multiplier_vars] = mvars
    zidx = [z[j] isa JuMP.VariableRef ? JuMP.index(z[j]) : error("internal: non-variable z") for j in 1:nz]
    elim = _bilinear_elimination!(model, ir)      # Parameter couplings → row coefficients (model/quad.jl)
    # ---- conditions
    lowered = LoweredCondition[]
    w = MonoWork()
    for c in ir.conditions
        rowid = Dict{PackedMono{B},Int}()
        monos = PackedMono{B}[]
        rowof(m) = get!(rowid, m) do
            push!(monos, m); length(monos)
        end
        # symmetry-adapted mode: rows only on orbit representatives (min monomial of a consistent orbit)
        ogens = get(c.info, :orbit_gens, nothing)
        ogroup = ogens === nothing ? nothing : get(c.info, :orbit_group, nothing)
        ogens !== nothing && ogroup === nothing && (ogroup = SymGroup(ogens; nvars = ir.nvars))
        ccache = ogroup === nothing ? nothing : CanonCache{B}(ogroup)
        LG = get(c.info, :linear_rows, nothing)
        linear_rows, pivots = LG === nothing ? (nothing, nothing) : get!(c.info, :linear_row_cache) do
            linear_row_map(c, LG, ir.options[:linear_projection])
        end
        gram_cache = LG === nothing ? nothing : get!(Dict, c.info, :linear_gram_columns)
        isrep(m) = pivots !== nothing ? m in pivots :
            ogens === nothing || AuxiliaryFunctions.isrep(ccache, m)
        # entries: (row, column key, value); column key: Int ≥ 1 → MOI var position in `vars`, 0 → constant
        vars = MOI.VariableIndex[]
        varpos = Dict{MOI.VariableIndex,Int}()
        posof(v) = get!(varpos, v) do
            push!(vars, v); length(vars)
        end
        Ir = Int[]; Jc = Int[]; Vv = Float64[]; Vp = ModP[]
        inexact_rows = Set{Int}()
        A, Apar = _param_split(elim, c)       # A at the current parameter values (model/quad.jl)
        rv = rowvals(A); nzv = nonzeros(A)
        for j in 1:size(A, 2), k in nzrange(A, j)
            m = c.monos[rv[k]]
            isrep(m) || continue
            r = rowof(m)
            push!(Ir, r); push!(Jc, j == 1 ? 0 : posof(zidx[j-1])); push!(Vv, _f64(nzv[k])); push!(Vp, ModP(nzv[k]))
        end
        A1 = param_matrix(c)
        pI = Int[]; pJ = Int[]; pV = Float64[]
        if A1 !== nothing
            if Apar !== nothing || (elim !== nothing && any(j -> !isempty(nzrange(A1, j)), elim.cols))
                throw(ArgumentError("condition $(c.name) cannot combine an affine parameter with a bilinear coupling"))
            end
            rv1 = rowvals(A1); vv1 = nonzeros(A1)
            for j in 1:size(A1, 2), k in nzrange(A1, j)
                m = c.monos[rv1[k]]
                isrep(m) || continue
                r = rowof(m)
                push!(pI, r); push!(pJ, j == 1 ? 0 : posof(zidx[j-1])); push!(pV, Float64(vv1[k]))
                # Only drop static rows using other static rows. Their replay is independent of θ.
                push!(inexact_rows, r)
            end
        end
        grams = Any[]
        bsizes = Int[]
        tvar = margin_var === nothing ? nothing : JuMP.index(margin_var)   # Gram margin: X = Y + t·I (model/quad.jl)
        if c.sense == :ge
            nfr = ideal_reducer(c)          # normal forms modulo ideal-mode equalities (passes/ideals.jl)
            paircache = IdDict{Any,Any}()
            for blk in c.blocks
                g = blk.localiser == 0 ? nothing : c.localisers[blk.localiser]
                if blk.F !== nothing
                    nfr === nothing || error("forced-zero face blocks are not yet supported together with ideal normal forms")
                    ogens === nothing || error("forced-zero face blocks are not yet supported with orbit-representative rows (non-diagonal symmetry)")
                    _lower_face_block!(model, blk, g, isrep, rowof, posof, Ir, Jc, Vv, Vp, grams, bsizes, w,
                        tvar === nothing ? 0 : posof(tvar))
                elseif blk.U === nothing
                    d = length(blk.basis)
                    Q = _psd_block(model, d)
                    push!(grams, Q); push!(bsizes, d)
                    for a in 1:d, b in a:d
                        mult = a == b ? 1 : 2
                        mab = monomul(blk.basis[a], blk.basis[b], w)
                        vi = 0
                        for (γ, gc) in (g === nothing ? ((one(PackedMono{B}), one(T)),) : g.terms)
                            gm = g === nothing ? mab : monomul(γ, mab, w)
                            # normal form modulo ideal-mode equalities (identity without a reducer)
                            for (mm, nf, np) in nf_terms(nfr, gm)
                                if ogens === nothing
                                    r = mm; f64 = nf; fp = np
                                else
                                    # Q need not be invariant: match the orbit average R(σ) at the
                                    # representative (coefficient s/|orbit| of every orbit member)
                                    r, sg, o = canon!(ccache, mm)
                                    sg == 0 && continue
                                    f64 = nf * sg / o; fp = np * ModP(sg) * inv(ModP(o))
                                end
                                vi == 0 && (vi = posof(JuMP.index(_gram_entry(Q, a, b))))
                                push!(Ir, rowof(r)); push!(Jc, vi); push!(Vv, -mult * f64 * _f64(gc)); push!(Vp, -ModP(mult) * fp * ModP(gc))
                                if a == b && tvar !== nothing
                                    # Gram margin X = Y + t·I: t enters like the diagonal entry (same row map)
                                    push!(Ir, rowof(r)); push!(Jc, posof(tvar)); push!(Vv, -f64 * _f64(gc)); push!(Vp, -fp * ModP(gc))
                                end
                            end
                        end
                    end
                else
                    nfr === nothing || linear_rows !== nothing || error("internal: ideal normal forms with orbit blocks")
                    tvar === nothing || error("gram_margin! is not supported with symmetry-adapted blocks")
                    if linear_rows !== nothing && !blk.hermitian
                        columns = get!(gram_cache, blk) do
                            _real_linear_gram_columns(blk, g, linear_rows, pivots)
                        end
                        _lower_real_linear_block!(model, blk, columns, rowof, posof, Ir, Jc, Vv, Vp, inexact_rows, grams, bsizes)
                    else
                        _lower_adapted_block!(model, blk, g, isrep, rowof, posof, Ir, Jc, Vv, Vp, inexact_rows, grams, bsizes, paircache, w; linear_rows)
                    end
                end
            end
            for (k, basis) in enumerate(c.eqmults)
                h = c.equalities[k]
                if linear_rows !== nothing
                    _lower_linear_multipliers!(model, h, basis, linear_rows, mvars, rowof, posof, Ir, Jc, Vv, Vp, w)
                elseif ogens === nothing
                    for β in basis
                        λ = JuMP.@variable(model, base_name = "λ"); push!(mvars, λ)
                        vi = posof(JuMP.index(λ))
                        for (γ, hc) in h.terms
                            push!(Ir, rowof(monomul(γ, β, w))); push!(Jc, vi); push!(Vv, -_f64(hc)); push!(Vp, -ModP(hc))
                        end
                    end
                else
                    # invariant multiplier: one variable per consistent orbit (signed orbit sum)
                    seenb = Set{PackedMono{B}}()
                    for β in basis
                        β in seenb && continue
                        orb, ok = mono_orbit(ogens, β)
                        union!(seenb, keys(orb))
                        ok || continue
                        λ = JuMP.@variable(model, base_name = "λ"); push!(mvars, λ)
                        vi = posof(JuMP.index(λ))
                        for (β2, sβ) in orb, (γ, hc) in h.terms
                            gm = monomul(γ, β2, w)
                            isrep(gm) || continue
                            push!(Ir, rowof(gm)); push!(Jc, vi); push!(Vv, -sβ * _f64(hc)); push!(Vp, -ModP(sβ) * ModP(hc))
                        end
                    end
                end
            end
        end
        nr = length(monos)
        nv = length(vars)
        # assemble rows (sum duplicates), constant column as position nv+1
        M = sparse(Ir, [j == 0 ? nv + 1 : j for j in Jc], Vv, nr, nv + 1)
        P = isempty(pI) ? nothing : sparse(pI, [j == 0 ? nv + 1 : j for j in pJ], pV, nr, nv + 1)
        Mt = if P === nothing
            sparse(transpose(M))
        else
            θ = Float64(c.info[:param_theta][])
            sparse(transpose(M + θ * P))
        end
        # dependent-row removal on the exact data (mod p), constant column last
        # Rows with symmetry-adapted or parameter-dependent coefficients are kept unconditionally.
        exact_idx = [r for r in 1:nr if !(r in inexact_rows)]
        keep = trues(nr)
        inconsistent = false
        # Dependence modulo p does not certify rational dependence: dropped rows are replayed on
        # the solution (`replay_dropped`); `:drop_dependent_rows => false` keeps every row.
        if !isempty(exact_idx) && get(ir.options, :drop_dependent_rows, true)
            rowsP = _modp_rows(nr, Ir, [j == 0 ? nv + 1 : j for j in Jc], Vp)
            k2, inconsistent = independent_rows(rowsP[exact_idx], nv + 1; constpos = nv + 1)
            keep[exact_idx] .= k2
        end
        inconsistent && @warn "condition $(c.name): exactly inconsistent rows (problem infeasible as posed)"
        kept = findall(keep)
        terms = MOI.VectorAffineTerm{Float64}[]
        consts = zeros(length(kept))
        rowscale = get(ir.options, :row_scaling, true)
        rsv = ones(length(kept))              # row equilibration factors (parameter rows reuse them)
        for (ri, r) in enumerate(kept)
            # power-of-two row equilibration (an exactly equivalent equation)
            rs = 1.0
            if rowscale
                mx = 0.0
                for k in nzrange(Mt, r)
                    mx = max(mx, abs(nonzeros(Mt)[k]))
                end
                mx > 0 && (rs = exp2(-round(log2(mx))))
            end
            rsv[ri] = rs
            for k in nzrange(Mt, r)
                col = rowvals(Mt)[k]; v = rs * nonzeros(Mt)[k]
                iszero(v) && continue
                if col == nv + 1
                    consts[ri] = v
                else
                    push!(terms, MOI.VectorAffineTerm(ri, MOI.ScalarAffineTerm(v, vars[col])))
                end
            end
        end
        cref = nothing
        if !isempty(kept)
            f = MOI.VectorAffineFunction(terms, consts)
            ci = MOI.add_constraint(JuMP.backend(model), f, MOI.Zeros(length(kept)))
            cref = JuMP.ConstraintRef(model, ci, JuMP.VectorShape())
        end
        dropped = findall(!, keep)
        drec = nothing
        if !isempty(dropped)
            # unscaled Float64 coefficients of the dropped rows (variable or `nothing` = constant)
            drec = (rows = [[(rowvals(Mt)[k] == nv + 1 ? nothing : vars[rowvals(Mt)[k]], nonzeros(Mt)[k])
                             for k in nzrange(Mt, r)] for r in dropped],
                    monos = monos[dropped], param = Dict{Int,Any}())
        end
        Apar === nothing || _record_param_rows!(model, elim, c, Apar, rowid, kept, zidx, cref, rsv;
            dropped = dropped, drec = drec)
        param = P === nothing ? nothing : _lower_param_rows(M, P, kept, vars, rsv, consts)
        push!(lowered, LoweredCondition(c.name, length(kept), nr - length(kept), bsizes, grams, cref, drec, rsv, param))
    end
    return z, Hf, lowered, (time_ns() - t0) / 1e9
end

function _lower_param_rows(M, P, kept, vars, scales, consts)
    pos = zeros(Int, size(M, 1))
    pos[kept] .= eachindex(kept)
    byvar = Pair{MOI.VariableIndex,Vector{ParamCoefficient}}[]
    constants = ParamCoefficient[]
    for j in axes(P, 2)
        isempty(nzrange(P, j)) && continue
        coeffs = j == size(P, 2) ? constants : ParamCoefficient[]
        for k in nzrange(P, j)
            r = rowvals(P)[k]
            i = pos[r]
            a0 = scales[i] * M[r, j]
            a1 = scales[i] * nonzeros(P)[k]
            push!(coeffs, (i, a0, a1))
        end
        j <= length(vars) && push!(byvar, vars[j] => coeffs)
    end
    return ParamRows(byvar, constants, consts)
end

function _apply_param!(m, cref, param::ParamRows, θ::Float64)
    rows(coeffs) = [(i, muladd(θ, a1, a0)) for (i, a0, a1) in coeffs]
    changes = [(v, rows(coeffs)) for (v, coeffs) in param.byvar]
    constants = rows(param.constants)
    all(isfinite(v) for (_, rs) in changes for (_, v) in rs) &&
        all(isfinite(v) for (_, v) in constants) ||
        throw(ArgumentError("parameter produces non-finite row coefficients"))
    backend = JuMP.backend(m)
    ci = JuMP.index(cref)
    for (v, rs) in changes
        MOI.modify(backend, ci, MOI.MultirowChange(v, rs))
    end
    if !isempty(constants)
        consts = copy(param.consts)
        for (i, v) in constants
            consts[i] = v
        end
        MOI.modify(backend, ci, MOI.VectorConstantChange(consts))
    end
    return
end

# Expand sparse adapted polynomial pairs by Gram variable. Cache the
# localiser times the projected monomial, including its Float64 conversion.
function _real_linear_gram_columns(blk::GramBlock{B}, g, rows, pivots) where {B}
    M = PackedMono{B}
    U = blk.U
    ix, vals = rowvals(U), nonzeros(U)
    d = blk.ncomp
    k = size(U, 2) ÷ d
    terms = g === nothing ? ((one(M), 1.0),) : [(m, Float64(c)) for (m, c) in g]
    monos = sort!(collect(pivots))
    rowid = Dict(m => i for (i, m) in enumerate(monos))
    projected = Dict{M,Vector{Pair{Int,Float64}}}()
    columns = Vector{Pair{M,Float64}}[]
    w = MonoWork()
    raw = SPoly{Float64,B}()
    col = zeros(length(monos))
    image_col = similar(col)
    for q in 1:k, p in 1:q
        empty!(raw.terms)
        fill!(col, 0.0)
        for comp in 0:d-1, a in nzrange(U, comp*k+p), b in nzrange(U, comp*k+q)
            m = monomul(blk.basis[ix[a]], blk.basis[ix[b]], w)
            addto!(raw, m, real(vals[a]) * real(vals[b]))
        end
        for (m, c) in raw
            image = get!(projected, m) do
                fill!(image_col, 0.0)
                for (gamma, gc) in terms, (mm, cc) in rows[monomul(m, gamma, w)]
                    image_col[rowid[mm]] += gc * Float64(cc)
                end
                [i => v for (i, v) in enumerate(image_col) if !iszero(v)]
            end
            for (i, cc) in image
                col[i] += c * cc
            end
        end
        push!(columns, [monos[i] => v for (i, v) in enumerate(col) if !iszero(v)])
    end
    return columns
end

function _lower_real_linear_block!(model, blk, columns, rowof, posof, Ir, Jc, Vv, Vp, inexact_rows, grams, bsizes)
    k = blocksize(blk)
    X = _psd_block(model, k)
    push!(grams, X); push!(bsizes, k)
    j = 0
    for q in 1:k, p in 1:q
        j += 1
        isempty(columns[j]) && continue
        vi = posof(JuMP.index(_gram_entry(X, p, q)))
        scale = p == q ? -1.0 : -2.0
        for (m, c) in columns[j]
            r = rowof(m)
            push!(Ir, r); push!(Jc, vi); push!(Vv, scale * c); push!(Vp, zero(ModP))
            push!(inexact_rows, r)
        end
    end
    return
end

"""
Lower a symmetry-adapted block: σ = mᵀ(U H U*)m (+ conjugate for Hermitian blocks).
Signed-permutation blocks match orbit representatives. Linear-action blocks
apply the exact projected row map after assembling the Gram coefficients.
"""
function _lower_adapted_block!(model, blk::GramBlock{B}, g, isrep, rowof, posof, Ir, Jc, Vv, Vp, inexact_rows,
        grams, bsizes, paircache, w; linear_rows = nothing) where {B}
    basis = blk.basis
    U = blk.U
    # ordered pairs (a, b) whose product (times a localiser term) is a representative
    pairs = get!(paircache, (basis, g)) do
        out = Tuple{Int,Int,PackedMono{B},Float64}[]
        for a in eachindex(basis), b in eachindex(basis)
            mab = monomul(basis[a], basis[b], w)
            if g === nothing
                (linear_rows !== nothing || isrep(mab)) && push!(out, (a, b, mab, 1.0))
            else
                for (γ, gc) in g.terms
                    gm = monomul(γ, mab, w)
                    (linear_rows !== nothing || isrep(gm)) && push!(out, (a, b, gm, Float64(gc)))
                end
            end
        end
        out
    end
    k = size(U, 2) ÷ blk.ncomp          # H is k×k, shared by the ncomp components U_i = U[:, (i-1)k+1 : ik]
    Ut = sparse(transpose(U))          # columns of Ut = rows of U
    rowsU = [(rowvals(Ut)[nzrange(Ut, a)], nonzeros(Ut)[nzrange(Ut, a)]) for a in 1:size(U, 1)]
    f = blk.hermitian ? 2.0 : 1.0
    # variables
    if !blk.hermitian
        X = _psd_block(model, k)
        push!(grams, X); push!(bsizes, k)
        xvar(p, q) = JuMP.index(_gram_entry(X, min(p, q), max(p, q)))
        yvar = nothing
    else
        if k == 1
            X = JuMP.@variable(model, lower_bound = 0.0)
            push!(grams, X); push!(bsizes, 1)
            xvar = (p, q) -> JuMP.index(X)
            yvar = nothing
        else
            H = JuMP.@variable(model, [1:k, 1:k] in JuMP.HermitianPSDCone())
            push!(grams, H); push!(bsizes, 2k)
            _onevar(e) = (length(e.terms) == 1 || error("internal: Hermitian entry"); first(keys(e.terms)))
            xvar = (p, q) -> JuMP.index(_onevar(real(H[min(p, q), max(p, q)])))
            yvar = (p, q) -> JuMP.index(_onevar(imag(H[min(p, q), max(p, q)])))   # Y_pq for p < q
        end
    end
    raw_monos = PackedMono{B}[]
    raw_ids = Dict{PackedMono{B},Int}()
    raw_rowof(m) = get!(raw_ids, m) do
        push!(raw_monos, m)
        length(raw_monos)
    end
    acc = Dict{Tuple{Int,Int},Float64}()        # (row, variable position) => coefficient
    for (a, b, prod, gc) in pairs
        ia, va = rowsU[a]; ib, vb = rowsU[b]
        (isempty(ia) || isempty(ib)) && continue
        r = linear_rows === nothing ? rowof(prod) : raw_rowof(prod)
        for (pp, up) in zip(ia, va), (qq, uq) in zip(ib, vb)
            cp, p = divrem(pp - 1, k); cq, q = divrem(qq - 1, k)
            cp == cq || continue
            p += 1; q += 1
            wv = up * conj(uq) * (f * gc)
            if abs(real(wv)) > 1e-15
                key = (r, posof(xvar(p, q)))
                acc[key] = get(acc, key, 0.0) - real(wv)
            end
            if yvar !== nothing && p != q && abs(imag(wv)) > 1e-15
                # H_pq = X_pq + i·Y_pq with Y antisymmetric; Re(H_pq·w) = X·Re w − Y_pq·Im w
                sgn = p < q ? 1.0 : -1.0
                key = (r, posof(yvar(p, q)))
                acc[key] = get(acc, key, 0.0) + sgn * imag(wv)
            end
        end
    end
    for ((r, vi), v) in acc
        abs(v) < 1e-14 && continue
        if linear_rows === nothing
            push!(Ir, r); push!(Jc, vi); push!(Vv, v); push!(Vp, zero(ModP))
            push!(inexact_rows, r)
        else
            for (m, c) in linear_rows[raw_monos[r]]
                i = rowof(m)
                push!(Ir, i); push!(Jc, vi); push!(Vv, v * Float64(c)); push!(Vp, zero(ModP))
                push!(inexact_rows, i)
            end
        end
    end
    return
end

function _lower_linear_multipliers!(model, h::SPoly{T,B}, basis, rows, mvars, rowof, posof, Ir, Jc, Vv, Vp, w) where {T,B}
    pivots = Dict{PackedMono{B},SPoly{QQ,B}}()
    for b in basis
        p = SPoly{QQ,B}()
        for (m, c) in h, (mm, cc) in rows[monomul(m, b, w)]
            addto!(p, mm, QQ(c) * cc)
        end
        polynomial_pivot!(pivots, p) === nothing && continue
        multiplier = JuMP.@variable(model, base_name = "lambda")
        push!(mvars, multiplier)
        vi = posof(JuMP.index(multiplier))
        for (m, c) in p
            push!(Ir, rowof(m)); push!(Jc, vi); push!(Vv, -Float64(c)); push!(Vp, -ModP(c))
        end
    end
    return
end

"Sum triplets mod p into sorted sparse rows (exact structural copy of the matching system)."
function _modp_rows(nr::Int, Ir, Jc, Vp)
    acc = [Dict{Int,ModP}() for _ in 1:nr]
    for (r, j, v) in zip(Ir, Jc, Vp)
        d = acc[r]
        x = get(d, j, zero(ModP)) + v
        iszero(x) ? delete!(d, j) : (d[j] = x)
    end
    rows = SRow[]
    for d in acc
        ks = sort!(collect(keys(d)))
        push!(rows, SRow(Int32.(ks), [d[k] for k in ks]))
    end
    return rows
end
