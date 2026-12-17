# Native lowering: the reduced IR becomes plain MOI through JuMP —
# reduced decisions as free variables, Gram blocks as PSD-cone variables, and
# one VectorAffineFunction-in-Zeros per condition (coefficient matching), with
# exactly dependent rows removed. Exact data are rounded to Float64 once here.

struct LoweredCondition
    name::String
    nrows::Int
    ndropped::Int
    blocks::Vector{Int}
    grams::Vector{Any}                    # Symmetric{VariableRef} / VariableRef per block
    constraint::Any                       # JuMP ConstraintRef (or nothing)
end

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
        JuMP.@constraint(model, ir.dec.jumpvar[i] == expr)
    end
    zidx = [z[j] isa JuMP.VariableRef ? JuMP.index(z[j]) : error("internal: non-variable z") for j in 1:nz]
    # ---- conditions
    lowered = LoweredCondition[]
    w = MonoWork()
    for c in ir.conditions
        rowid = Dict{PackedMono{B},Int}()
        monos = PackedMono{B}[]
        rowof(m) = get!(rowid, m) do
            push!(monos, m); length(monos)
        end
        # entries: (row, column key, value); column key: Int ≥ 1 → MOI var position in `vars`, 0 → constant
        vars = MOI.VariableIndex[]
        varpos = Dict{MOI.VariableIndex,Int}()
        posof(v) = get!(varpos, v) do
            push!(vars, v); length(vars)
        end
        Ir = Int[]; Jc = Int[]; Vv = Float64[]; Vp = ModP[]
        A = c.A
        rv = rowvals(A); nzv = nonzeros(A)
        for j in 1:size(A, 2), k in nzrange(A, j)
            r = rowof(c.monos[rv[k]])
            push!(Ir, r); push!(Jc, j == 1 ? 0 : posof(zidx[j-1])); push!(Vv, _f64(nzv[k])); push!(Vp, ModP(nzv[k]))
        end
        grams = Any[]
        bsizes = Int[]
        if c.sense == :ge
            for blk in c.blocks
                d = length(blk.basis)
                Q = _psd_block(model, d)
                push!(grams, Q); push!(bsizes, d)
                g = blk.localiser == 0 ? nothing : c.localisers[blk.localiser]
                for a in 1:d, b in a:d
                    vi = posof(JuMP.index(_gram_entry(Q, a, b)))
                    mult = a == b ? 1.0 : 2.0
                    mab = monomul(blk.basis[a], blk.basis[b], w)
                    if g === nothing
                        push!(Ir, rowof(mab)); push!(Jc, vi); push!(Vv, -mult); push!(Vp, -ModP(Int(mult)))
                    else
                        for (γ, gc) in g.terms
                            push!(Ir, rowof(monomul(γ, mab, w))); push!(Jc, vi); push!(Vv, -mult * _f64(gc))
                            push!(Vp, -ModP(Int(mult)) * ModP(gc))
                        end
                    end
                end
            end
            for (k, basis) in enumerate(c.eqmults)
                h = c.equalities[k]
                for β in basis
                    λ = JuMP.@variable(model, base_name = "λ")
                    vi = posof(JuMP.index(λ))
                    for (γ, hc) in h.terms
                        push!(Ir, rowof(monomul(γ, β, w))); push!(Jc, vi); push!(Vv, -_f64(hc)); push!(Vp, -ModP(hc))
                    end
                end
            end
        end
        nr = length(monos)
        nv = length(vars)
        # assemble rows (sum duplicates), constant column as position nv+1
        M = sparse(Ir, [j == 0 ? nv + 1 : j for j in Jc], Vv, nr, nv + 1)
        Mt = sparse(transpose(M))
        # dependent-row removal on the exact data (mod p), constant column last
        rowsP = _modp_rows(nr, Ir, [j == 0 ? nv + 1 : j for j in Jc], Vp)
        keep, inconsistent = independent_rows(rowsP, nv + 1; constpos = nv + 1)
        inconsistent && @warn "condition $(c.name): exactly inconsistent rows (problem infeasible as posed)"
        kept = findall(keep)
        terms = MOI.VectorAffineTerm{Float64}[]
        consts = zeros(length(kept))
        for (ri, r) in enumerate(kept)
            for k in nzrange(Mt, r)
                col = rowvals(Mt)[k]; v = nonzeros(Mt)[k]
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
        push!(lowered, LoweredCondition(c.name, length(kept), nr - length(kept), bsizes, grams, cref))
    end
    return z, Hf, lowered, (time_ns() - t0) / 1e9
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
