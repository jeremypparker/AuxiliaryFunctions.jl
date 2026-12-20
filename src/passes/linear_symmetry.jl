# Close the monomial coordinate space under each generator. Checking the
# generators suffices because their inverses are powers in the finite group.
function _linear_basis(basis, R, G)
    closed = Set(basis)
    queue = copy(basis)
    for m in queue, k in G.generators, mm in keys(act(R.actions[k], m).terms)
        mm in closed && continue
        push!(closed, mm)
        push!(queue, mm)
    end
    return sort!(queue)
end

function _linear_action_matrices(G, R, basis)
    pos = Dict(m => i for (i, m) in enumerate(basis))
    n = length(basis)
    return map(R.actions) do s
        P = zeros(n, n)
        for (j, m) in enumerate(basis), (mm, c) in act(s, m)
            P[pos[mm], j] = Float64(c)
        end
        P
    end
end

function _wd_average(Ps, X)
    Y = zero(X)
    for P in Ps
        Y .+= P * X * P'
    end
    return Y ./ length(Ps)
end

function _linear_isotypic_pieces(Ps, Z, gens, rng)
    n = size(Z, 1)
    A = _wd_average(Ps, randn(rng, n, n))
    pieces = _wd_pieces(A, Z, gens)
    pieces === nothing && return nothing
    classes = Vector{_WdPiece}()
    for pc in pieces
        i = findfirst(c -> abs(c.ω - pc.ω) <= 1e-6 * max(1.0, abs(pc.ω)), classes)
        copies = pc.V
        if i === nothing
            push!(classes, _WdPiece(pc.ω, pc.t, [first(copies)]))
            i = length(classes)
            copies = @view copies[2:end]
        end
        c = classes[i]
        ref = first(c.V)
        d = size(ref, 2)
        pc.t == c.t && size(first(pc.V), 2) == d || return nothing
        for V in copies
            Y = _wd_average(Ps, randn(rng, n, n))
            B = ref' * Y * V
            s = norm(B) / sqrt(d)
            s > 1e-8 * norm(Y) || return nothing
            norm(B' * B - s^2 * I) <= 1e-6 * s^2 || return nothing
            W = V * (B' / s)
            all(P -> norm(P * W - W * (ref' * P * ref)) <= 1e-6 * sqrt(d), gens) ||
                return nothing
            push!(c.V, pc.t == 1 ? complex.(real.(W)) : W)
        end
    end
    # Character of the real action on End(V). Detects reducible eigenvalue
    # clusters or a misclassified real, complex or quaternionic component.
    dim = sum(c -> (c.t == 2 ? 2 : 1) * length(c.V)^2, classes)
    expected = sum(P -> tr(P)^2, Ps) / length(Ps)
    return abs(dim - expected) <= 1e-5 ? classes : nothing
end

function isotypic_blocks(G::LinearGroup, R::LinearReynolds, basis; rng = MersenneTwister(1))
    isempty(basis) && return IsoBlock[]
    Ps = _linear_action_matrices(G, R, basis)
    # The matrix action on coefficient vectors need not be orthogonal.
    # The group-averaged metric M = C'C makes C*P/C orthogonal.
    metric = sum(P -> P' * P, Ps) / length(Ps)
    C = cholesky(Symmetric(metric); check = false)
    issuccess(C) || throw(ArgumentError("SymmetryBlocks: ill-conditioned linear action on Gram basis"))
    S = C.U
    orthogonal = [S * P / S for P in Ps]
    n = length(basis)
    all(P -> norm(P' * P - I) <= 1e-7 * sqrt(n), orthogonal) ||
        throw(ArgumentError("SymmetryBlocks: ill-conditioned linear action on Gram basis"))
    gens = orthogonal[G.generators]
    classes = nothing
    counts = zeros(Int, length(Ps))
    for k in G.conjugacy
        counts[k] += 1
    end
    for _ in 1:4
        weights = randn(rng, length(Ps))
        Z = sum((weights[k] / counts[k]) * P for (k, P) in zip(G.conjugacy, orthogonal))
        classes = _linear_isotypic_pieces(orthogonal, Z, gens, rng)
        classes === nothing || break
    end
    classes === nothing && throw(ArgumentError("SymmetryBlocks: could not validate the linear Wedderburn decomposition"))
    return [begin
        m = length(c.V)
        d = size(first(c.V), 2)
        U = hcat((hcat((V[:, i] for V in c.V)...) for i in 1:d)...)
        IsoBlock(S \ U, m, d, c.t != 1)
    end for c in classes]
end

function _check_linear_scales(ir, u)
    has_linear_action(ir.symmetries) || return
    all(g -> all(edge -> u[first(edge)] == u[last(edge)], action_edges(g)), ir.symmetries) ||
        throw(ArgumentError("linear symmetry requires equal scaling exponents for variables mixed by any generator"))
end

function linear_symmetry_blocks!(ir::ProblemIR{T,B}, rng) where {T,B}
    G = ir.options[:linear_group]::LinearGroup
    any(r -> r.pass == "CheckSymmetry", ir.log) ||
        throw(ArgumentError("SymmetryBlocks requires CheckSymmetry before adapting a linear action"))
    isempty(get(ir.options, :forced_zeros, [])) ||
        throw(ArgumentError("ForcedZeros is unsupported with linear symmetry blocks"))
    R = LinearReynolds(G, SPoly{T,B})
    before = Int[]
    after = Int[]
    for c in ir.conditions
        c.sense == :ge || continue
        adapted = GramBlock{B}[]
        for blk in c.blocks
            push!(before, length(blk.basis))
            basis = _linear_basis(blk.basis, R, G)
            for ib in isotypic_blocks(G, R, basis; rng)
                U = sparse(ib.U)
                droptol!(U, 1e-13)
                push!(adapted, GramBlock{B}(blk.localiser, basis, U, ib.hermitian, ib.d))
                push!(after, ib.hermitian && ib.m > 1 ? 2ib.m : ib.m)
            end
        end
        c.blocks = adapted
        c.info[:linear_rows] = G
    end
    return ("$(summarize_blocks(before)) → $(summarize_blocks(after)); exact projected coefficient rows (linear actions have no signed-monomial orbits)",
        (; before, after))
end

# Match coordinates on the image of NF ∘ Reynolds. Every left-hand side
# column already lies in that image. Averaging Gram products also guarantees
# invariance of the represented SOS when the numerical basis has roundoff.
function linear_row_map(c::ConditionIR{T,B}, G::LinearGroup) where {T,B}
    P = SPoly{QQ,B}
    R = LinearReynolds(G, P)
    idx = get(c.info, :ideal, Int[])
    nf = isempty(idx) ? nothing :
        NFReducer([convert_poly(P, c.equalities[k]) for k in idx], c.info[:ideal_leads])
    M = PackedMono{B}
    w = MonoWork()
    input = Set(c.monos)
    seen = Set{Tuple{Int,Vector{M}}}()
    for b in c.blocks
        key = (b.localiser, b.basis)
        key in seen && continue
        push!(seen, key)
        gmons = b.localiser == 0 ? (one(M),) : keys(c.localisers[b.localiser].terms)
        for (a, ma) in enumerate(b.basis), j in a:length(b.basis)
            m = monomul(ma, b.basis[j], w)
            for g in gmons
                push!(input, monomul(g, m, w))
            end
        end
    end
    for (h, basis) in zip(c.equalities, c.eqmults), b in basis, m in keys(h.terms)
        push!(input, monomul(m, b, w))
    end
    image = Dict{M,P}()
    pivots = Dict{M,P}()
    for m in sort!(collect(input))
        p = reynolds(R, m)
        p = nf === nothing ? p : normal_form(nf, p)
        image[m] = p
        polynomial_pivot!(pivots, p)
    end
    rows = Dict(m => [(mm, cc) for (mm, cc) in p if haskey(pivots, mm)] for (m, p) in image)
    return rows, Set(keys(pivots))
end
