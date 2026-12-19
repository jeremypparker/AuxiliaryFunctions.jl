# Facial reduction of user PSD decisions (JuMP PSD matrices that enter
# conditions, e.g. Q in quad(a, Q)).
#
# Every row α that Cancellation eliminated (A[α,:] ≡ 0 although C[α,:] ≠ 0)
# is an implied linear constraint C[α,:]·d = 0 on the original decisions. A
# combination ℓ = Σ_α c_α C[α,:] that involves only entries of PSD matrices
# reads Σ_Q ⟨Y_Q, Q⟩ = 0. If every Y_Q is (exactly) PSD — or every one NSD —
# each term vanishes, so Q·Y_Q = 0: Q lies on the face Q = N Q′ Nᵀ with N an
# exact basis of ker Y_Q. Without this, a period certificate whose high-degree
# part −(Lg)ᵀQ(Lg) must cancel forces Q singular and the solver never sees a
# strictly feasible point (Slater fails, SLOW_PROGRESS).
#
# Combinations: c_α = x_k^α at random small-integer points x_k, one degree at a
# time (for the top degree this evaluates the top form, which is a negative Gram
# form −Σ (a_top)ᵀQ(a_top)). Every exposing matrix is checked exactly (rational
# LDLᵀ), so the reduction is sound whatever produced the candidates. The face is
# applied to the JuMP model after lowering (`apply_param_faces!`): the user's PSD
# constraint on Q is replaced by Q = N Q′ Nᵀ, Q′ ⪰ 0 (an exactly equivalent model).

"Find exact faces of user PSD matrices implied by coefficient constraints for every parameter value."
Base.@kwdef struct ParamFaces <: AbstractPass
    npoints::Int = 6
    seed::Int = 3
    maxrounds::Int = 4
end

"Upper-triangle (column-major) index pairs of an r×r PSDConeTriangle vector."
function _tri_pairs(r::Int)
    out = Tuple{Int,Int}[]
    for j in 1:r, i in 1:j
        push!(out, (i, j))
    end
    return out
end

"User PSD matrices among the decisions: (constraint ref, r, [(i,j) => decision index])."
function _psd_decisions(ir::ProblemIR)
    decidx = Dict{JuMP.VariableRef,Int}()
    for (i, v) in enumerate(ir.dec.jumpvar)
        v === nothing || (decidx[v] = i)
    end
    isempty(decidx) && return Any[]
    model = JuMP.owner_model(first(keys(decidx)))
    out = Any[]
    for c in JuMP.all_constraints(model, Vector{JuMP.VariableRef}, MOI.PositiveSemidefiniteConeTriangle)
        f = JuMP.constraint_object(c).func
        any(v -> haskey(decidx, v), f) || continue
        r = JuMP.constraint_object(c).set.side_dimension
        pairs = _tri_pairs(r)
        idx = [get(decidx, v, 0) for v in f]
        push!(out, (cref = c, r = r, pairs = pairs, idx = idx, vars = f))
    end
    return out
end

"Exact PSD test of a symmetric rational matrix (LDLᵀ with pivoting on the diagonal)."
function _is_psd_exact(Y::Matrix{Rational{BigInt}})
    A = copy(Y)
    n = size(A, 1)
    active = collect(1:n)
    while !isempty(active)
        k = argmax(i -> A[i, i], active)
        p = A[k, k]
        if p < 0
            return false
        elseif iszero(p)
            # zero diagonal: the whole row must vanish
            all(i -> iszero(A[k, i]), active) || return false
            filter!(!=(k), active)
            continue
        end
        filter!(!=(k), active)
        for i in active, j in active
            A[i, j] -= A[i, k] * A[k, j] / p
        end
    end
    return true
end

"Exact rational basis (columns) of the kernel of a symmetric matrix."
function _nullbasis(Y::Matrix{Rational{BigInt}})
    n = size(Y, 1)
    E = copy(Y)
    piv = Int[]
    r = 1
    for j in 1:n
        r > n && break
        k = findfirst(i -> !iszero(E[i, j]), r:n)
        k === nothing && continue
        k += r - 1
        E[r, :], E[k, :] = E[k, :], E[r, :]
        E[r, :] ./= E[r, j]
        for i in 1:n
            i == r && continue
            iszero(E[i, j]) || (E[i, :] .-= E[i, j] .* E[r, :])
        end
        push!(piv, j); r += 1
    end
    free = setdiff(1:n, piv)
    N = zeros(Rational{BigInt}, n, length(free))
    for (k, j) in enumerate(free)
        N[j, k] = 1
        for (pr, pj) in enumerate(piv)
            N[pj, k] = -E[pr, j]
        end
    end
    return N
end

function run_pass!(p::ParamFaces, ir::ProblemIR{T,B}) where {T,B}
    @_timed_pass ir passname(p) begin
        mats = _psd_decisions(ir)
        faces = Dict{Int,Matrix{Rational{BigInt}}}()     # matrix index => accumulated PSD exposing matrix
        if !isempty(mats)
            owner = Dict{Int,Tuple{Int,Int,Int}}()       # decision => (matrix, i, j)
            for (q, M) in enumerate(mats), (k, (i, j)) in enumerate(M.pairs)
                M.idx[k] == 0 || (owner[M.idx[k]] = (q, i, j))
            end
            rng = MersenneTwister(p.seed)
            for c in ir.conditions
                # implied rows: eliminated by Cancellation (A row ≡ 0, C row ≠ 0)
                live = falses(length(c.monos))
                for r in support_rows(c)
                    live[r] = true
                end
                Ct = sparse(transpose(c.C))
                bydeg = Dict{Int,Vector{Int}}()
                for r in 1:length(c.monos)
                    (live[r] || isempty(nzrange(Ct, r))) && continue
                    push!(get!(() -> Int[], bydeg, degree(c.monos[r])), r)
                end
                for δ in sort!(collect(keys(bydeg)); rev = true), _ in 1:p.npoints
                    x = [Rational{BigInt}(rand(rng, -3:3)) for _ in 1:ir.nvars]
                    ℓ = Dict{Int,Rational{BigInt}}()
                    for r in bydeg[δ]
                        xr = evalmono(c.monos[r], x)
                        iszero(xr) && continue
                        for k in nzrange(Ct, r)
                            j = rowvals(Ct)[k]
                            ℓ[j] = get(ℓ, j, zero(Rational{BigInt})) + xr * Rational{BigInt}(nonzeros(Ct)[k])
                        end
                    end
                    filter!(kv -> !iszero(kv[2]), ℓ)
                    isempty(ℓ) && continue
                    all(j -> haskey(owner, j), keys(ℓ)) || continue
                    Ys = Dict{Int,Matrix{Rational{BigInt}}}()
                    for (j, v) in ℓ
                        q, i, jj = owner[j]
                        Y = get!(() -> zeros(Rational{BigInt}, mats[q].r, mats[q].r), Ys, q)
                        if i == jj
                            Y[i, i] += v
                        else
                            Y[i, jj] += v / 2; Y[jj, i] += v / 2
                        end
                    end
                    sg = all(_is_psd_exact, values(Ys)) ? 1 : all(Y -> _is_psd_exact(-Y), values(Ys)) ? -1 : 0
                    sg == 0 && continue
                    for (q, Y) in Ys
                        acc = get!(() -> zeros(Rational{BigInt}, mats[q].r, mats[q].r), faces, q)
                        acc .+= sg .* Y
                    end
                end
            end
        end
        applied = Any[]
        for (q, Y) in faces
            N = _nullbasis(Y)
            size(N, 2) < mats[q].r || continue
            push!(applied, (cref = mats[q].cref, vars = mats[q].vars, r = mats[q].r, N = N))
        end
        ir.options[:param_faces] = applied
        ("$(length(mats)) PSD matrices; faces " * join(["$(a.r)→$(size(a.N, 2))" for a in applied], ", "),
            (; nmatrices = length(mats), faces = [(a.r, size(a.N, 2)) for a in applied]))
    end
end

"""
Replace each user PSD constraint on Q by Q = N Q′ Nᵀ, Q′ ⪰ 0 (exact face from
`ParamFaces`). Called by `compile!` after lowering.
"""
function apply_param_faces!(m, ir::ProblemIR)
    for f in get(ir.options, :param_faces, Any[])
        k = size(f.N, 2)
        Nf = Float64.(f.N)
        JuMP.delete(m, f.cref)
        Qp = k == 0 ? nothing : JuMP.@variable(m, [1:k, 1:k], PSD, base_name = "Qface")
        for (idx, (i, j)) in enumerate(_tri_pairs(f.r))
            v = f.vars[idx]
            if k == 0
                JuMP.@constraint(m, v == 0)
            else
                JuMP.@constraint(m, v == sum(Nf[i, a] * Nf[j, b] * Qp[a, b] for a in 1:k, b in 1:k))
            end
        end
        push!(get!(() -> Any[], aux(m).options, :param_face_vars), (vars = f.vars, r = f.r, N = f.N, Qp = Qp))
    end
    return
end
