# Orbit-representative build.
#
# When the declared symmetry group G moves variables (some generator is not a
# pure sign change), every column of every condition is a G-invariant
# polynomial. An invariant polynomial is determined by its coefficients on one
# representative monomial per consistent orbit (p_{gβ} = s(g,β) p_β), so the IR
# stores only those rows: `c.monos` are orbit representatives and
# `c.info[:orbit_rows] = true`, `c.info[:orbit_group] = G`.
#
# Columns are never expanded over whole orbits. Each symmetrised ansatz element
# is e = φ·R(seed) with R the Reynolds operator and `seed` small (a single
# monomial for orbit sums). Every operator in a condition (Lie, ∂t, at(t=…),
# multiplication by invariant known polynomials) commutes with G, so
#     op(e) = φ·R(op(seed)),   R(β) at its representative = s_β / |orbit(β)|,
# i.e. a column costs one operator application to the seed plus one
# canonicalisation per output term.
#
# Equivariance of the dynamics and invariance of all known data are checked
# exactly here (the projection would otherwise silently symmetrise a
# non-symmetric problem).

uses_orbit_rows(p::AuxProblem) = !has_linear_action(p.symmetries) && any(g -> !is_diagonal(g), p.symmetries)

"Seed table: element k of the symmetrised table equals factor[k] · R(seed element k)."
struct SeedTable{T,B}
    tab::ElementTable{T,B}
    factor::Vector{T}
end

"Orbit sum Σ_{m'∈O(rep)} s_{m'} x^{m'} (signs relative to rep)."
function orbit_sum(G::SymGroup, rep::PackedMono{B}, ::Type{T}, w::GroupWork = GroupWork()) where {T,B}
    o, _ = orbit(G, rep, w)
    p = SPoly{T,B}()
    for (m, s) in o
        addto!(p.terms, m, s == 1 ? one(T) : -one(T))
    end
    return p
end

"Exact Reynolds projection via canonicalisation."
function reynolds_canon(G::SymGroup, p::SPoly{T,B}, w::GroupWork = GroupWork()) where {T,B}
    acc = Dict{PackedMono{B},T}()
    osz = Dict{PackedMono{B},Int}()
    for (β, c) in p.terms
        r, s, o = canon(G, β, w)
        s == 0 && continue
        addto!(acc, r, s == 1 ? c : -c)
        osz[r] = o
    end
    out = SPoly{T,B}()
    for (r, a) in acc
        add!(out, orbit_sum(G, r, T, w), a / convert(T, osz[r]))
    end
    return out
end

"""
Symmetrise an element table over G (as `symmetrize_table`) and return the
explicit invariant elements together with their seeds.
"""
function symmetrize_table_orbit(tab::ElementTable{T,B}, G::SymGroup) where {T,B}
    gens = G.gens
    w = GroupWork()
    inv_atom = [all(g -> is_invariant(g, a), gens) for a in tab.atoms]
    atoms = copy(tab.atoms)
    aindex = Dict{SPoly{T,B},Int}(a => i for (i, a) in enumerate(atoms))
    satoms = copy(tab.atoms)
    sindex = Dict{SPoly{T,B},Int}(a => i for (i, a) in enumerate(satoms))
    newatom!(p) = get!(aindex, p) do
        push!(atoms, p); length(atoms)
    end
    newseed!(p) = get!(sindex, p) do
        push!(satoms, p); length(satoms)
    end
    seen = Set{Any}()
    els = Vector{Vector{Int}}(); sels = Vector{Vector{Int}}(); fac = T[]
    for (k, el) in enumerate(tab.elements)
        noninv = [a for a in el if !inv_atom[a]]
        if isempty(noninv)
            key = (:el, sort(el))
            key in seen && continue
            push!(seen, key)
            push!(els, el); push!(sels, el); push!(fac, one(T))
        elseif length(noninv) == 1 && length(tab.atoms[noninv[1]]) == 1
            a = noninv[1]
            m, cm = first(tab.atoms[a].terms)
            rep, s, o = canon(G, m, w)
            s == 0 && continue
            rest = sort([b for b in el if b != a])
            key = (:orb, rest, rep)
            key in seen && continue
            push!(seen, key)
            push!(els, vcat(rest, newatom!(orbit_sum(G, rep, T, w))))
            push!(sels, vcat(rest, newseed!(SPoly{T,B}(rep, one(T)))))
            push!(fac, convert(T, o))
        else
            p = element_poly(tab, k)
            r = reynolds_canon(G, p, w)
            iszero(r) && continue
            lead = minimum(keys(r.terms))
            λ = inv(r[lead])
            r = λ * r
            key = (:poly, r)
            key in seen && continue
            push!(seen, key)
            push!(els, [newatom!(r)]); push!(sels, [newseed!(p)]); push!(fac, λ)
        end
    end
    return ElementTable{T,B}(atoms, els), SeedTable{T,B}(ElementTable{T,B}(satoms, sels), fac)
end

function _check_invariant(G::SymGroup, p::SPoly, what)
    for (gi, g) in enumerate(G.gens)
        is_invariant(g, p) || throw(ArgumentError("declared symmetry #$gi does not leave $what invariant"))
    end
end

"Column builder for one condition on orbit representatives (CSC assembled per column)."
function build_condition_orbit(ctx::BuildCtx{T,B}, cond::AuxCondition, G::SymGroup,
        seeds::Vector{SeedTable{T,B}}) where {T,B}
    cache = CanonCache{B}(G)
    rowid = Dict{PackedMono{B},Int32}()
    monos = PackedMono{B}[]
    cols = _orbit_columns!(ctx, cond.spec.expr, cond.name, G, seeds, cache, rowid, monos)
    par = cond.parametric === nothing ? nothing :
        _orbit_columns!(ctx, cond.parametric, cond.name, G, seeds, cache, rowid, monos)
    return monos, cols, par
end

function _orbit_columns!(ctx::BuildCtx{T,B}, expr::AuxAffine, name, G, seeds, cache, rowid, monos) where {T,B}
    lt = linearize(ctx, expr)
    _check_invariant(G, lt.constant, "the known part of condition $name")
    for (_, p) in lt.scalars
        _check_invariant(G, p, "a scalar coefficient of condition $name")
    end
    for (q, _, _) in lt.funterms
        _check_invariant(G, q, "a known multiplier in condition $name")
    end
    cols = Dict{Int,Tuple{Vector{Int32},Vector{T}}}()
    function emit!(col::Int, acc::Dict{PackedMono{B},T})
        isempty(acc) && return
        rs = Vector{Int32}(undef, length(acc)); vs = Vector{T}(undef, length(acc))
        k = 0
        for (m, c) in acc
            r = get!(rowid, m) do
                push!(monos, m)
                Int32(length(monos))
            end
            k += 1; rs[k] = r; vs[k] = c
        end
        p = sortperm(rs)
        cols[col] = (rs[p], vs[p])
    end
    "restriction of an invariant polynomial to representatives"
    function restrict(p::SPoly{T,B})
        acc = Dict{PackedMono{B},T}()
        for (β, c) in p.terms
            r, s, _ = canon!(cache, β)
            (s == 0 || r != β) && continue
            acc[β] = c
        end
        acc
    end
    emit!(1, restrict(lt.constant))
    for (v, p) in lt.scalars
        idx = get!(ctx.scalar_index, v) do
            push_decision!(ctx.dec, :scalar, v, 0, 0)
        end
        emit!(idx, restrict(p))
    end
    byf = Dict{Int,Vector{Tuple{SPoly{T,B},Vector{Any}}}}()
    for (q, ops, f) in lt.funterms
        push!(get!(() -> Tuple{SPoly{T,B},Vector{Any}}[], byf, f), (q, ops))
    end
    for f in sort!(collect(keys(byf)))
        st = seeds[f]
        terms = byf[f]
        memo = Dict{Any,SPoly{T,B}}()
        for k in eachindex(st.tab.elements)
            acc = Dict{PackedMono{B},T}()
            φ = st.factor[k]
            for (q, ops) in terms
                col = element_column(ctx, st.tab, k, ops, memo)
                iszero(col) && continue
                _is_one(q) || (col = col * q)
                for (β, c) in col.terms
                    r, s, o = canon!(cache, β)
                    s == 0 && continue
                    v = φ * c / convert(T, o)
                    addto!(acc, r, s == 1 ? v : -v)
                end
            end
            emit!(ctx.offsets[f] + k, acc)
        end
    end
    return cols
end

"Assemble a CSC matrix from per-column (rows, values)."
function _assemble_csc(cols::Dict{Int,Tuple{Vector{Int32},Vector{T}}}, nrows::Int, ncols::Int) where {T}
    colptr = Vector{Int}(undef, ncols + 1)
    nnzt = sum(length(c[1]) for c in values(cols); init = 0)
    rowval = Vector{Int}(undef, nnzt); nzval = Vector{T}(undef, nnzt)
    p = 1
    for j in 1:ncols
        colptr[j] = p
        c = get(cols, j, nothing)
        c === nothing && continue
        rs, vs = c
        for q in eachindex(rs)
            rowval[p] = rs[q]; nzval[p] = vs[q]; p += 1
        end
        delete!(cols, j)          # free as we go
    end
    colptr[ncols+1] = p
    return SparseMatrixCSC(nrows, ncols, colptr, rowval, nzval)
end
