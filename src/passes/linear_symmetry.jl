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
        I = Int[]; J = Int[]; V = Float64[]
        for (j, m) in enumerate(basis), (mm, c) in act(s, m)
            push!(I, pos[mm]); push!(J, j); push!(V, Float64(c))
        end
        sparse(I, J, V, n, n)
    end
end

# On each multihomogeneous space C = (I+r+r⁻¹)/3 projects to the
# rotation-fixed space. C(I±s)/2 give the one-dimensional isotypics.
# (I-C)(I+s)/2 picks one line per standard copy. With v on that
# line, (r-r⁻¹)v/√3 gives the second component in a common orthogonal
# representation of r and s, independently of the choice of v.
function _dihedral3_component(R::LinearReynolds{T,B}, basis) where {T,B}
    r, ri, s = R.dihedral3
    a, ai, reflection = R.actions[r], R.actions[ri], R.actions[s]
    P = SPoly{T,B}
    bases = ntuple(_ -> P[], 4)
    pivots = ntuple(_ -> Dict{PackedMono{B},P}(), 3)
    for m in basis
        seed = P(m, one(T))
        reflected = act(reflection, m)
        for (k, sign) in ((1, one(T)), (2, -one(T)))
            p = add!(copy(seed), reflected, sign)
            iszero(p) && continue
            c = copy(p)
            add!(add!(c, act(a, p)), act(ai, p))
            pivot = polynomial_pivot!(pivots[k], c)
            pivot === nothing || push!(bases[k], pivots[k][pivot])
            k == 1 || continue
            q = add!(p, c, -inv(convert(T, 3)))
            pivot = polynomial_pivot!(pivots[3], q)
            pivot === nothing && continue
            v = pivots[3][pivot]
            push!(bases[3], v)
            push!(bases[4], act(a, v) - act(ai, v))
        end
    end
    sum(length, bases) == length(basis) || error("incomplete D3 isotypic decomposition")
    return bases
end

function _multidegree(m::PackedMono{B}, components, n) where {B}
    counts = zeros(Int, n)
    bits = m.bits
    while bits != 0
        counts[components[Int(bits & slotmask(PackedMono{B}))]] += 1
        bits >>= B
    end
    return Tuple(counts)
end

function _dihedral3_blocks(G, R::LinearReynolds{T,B}, basis, cache, nf) where {T,B}
    M = PackedMono{B}
    P = SPoly{T,B}
    spaces = Dict{Tuple,Vector{M}}()
    n = maximum(G.components; init = 0)
    for m in basis
        push!(get!(() -> M[], spaces, _multidegree(m, G.components, n)), m)
    end
    bases = ntuple(_ -> P[], 4)
    counts = NTuple{3,Int}[]
    quotient = ntuple(_ -> Dict{M,P}(), 3)
    for key in sort!(collect(keys(spaces)))
        part = spaces[key]
        piece = get!(() -> _dihedral3_component(R, part), cache, part)
        if nf !== nothing
            # Normal form is equivariant for the induced quotient action.
            # In the standard isotypic, independence of the reflection-even
            # components is equivalent to independence of the full copies.
            keep = ntuple(3) do k
                [i for i in eachindex(piece[k])
                    if polynomial_pivot!(quotient[k], normal_form(nf, piece[k][i])) !== nothing]
            end
            piece = (piece[1][keep[1]], piece[2][keep[2]], piece[3][keep[3]], piece[4][keep[3]])
        end
        foreach(append!, bases, piece)
        push!(counts, ntuple(k -> length(piece[k]), 3))
    end
    pos = Dict(m => i for (i, m) in enumerate(basis))
    blocks = IsoBlock[]
    for k in 1:3
        m = length(bases[k])
        m == 0 && continue
        d = k == 3 ? 2 : 1
        I = Int[]; J = Int[]; V = ComplexF64[]
        for comp in 1:d, j in 1:m
            v = bases[k+comp-1][j]
            # A common scale for both components keeps the intertwining.
            scale = maximum(abs ∘ Float64, values(bases[k][j].terms))
            denom = scale * (comp == 2 ? sqrt(3.0) : 1.0)
            for (mm, c) in v
                val = Float64(c) / denom
                isfinite(val) && !iszero(val) ||
                    throw(ArgumentError("SymmetryBlocks: ill-conditioned linear action on Gram basis"))
                push!(I, pos[mm]); push!(J, (comp-1)*m+j); push!(V, val)
            end
        end
        U = sparse(I, J, V, length(basis), m*d)
        # Condition each multidegree independently. Applying the same change
        # to the copy indices of every component preserves their alignment.
        change = spzeros(ComplexF64, m, m)
        offset = 0
        for count in counts
            js = offset+1:offset+count[k]
            offset += count[k]
            isempty(js) && continue
            metric = sum(0:d-1) do i
                W = U[:, js .+ i*m]
                Matrix(W' * W)
            end
            C = cholesky(Hermitian(metric); check = false)
            issuccess(C) ||
                throw(ArgumentError("SymmetryBlocks: ill-conditioned linear action on Gram basis"))
            change[js, js] = inv(C.U)
        end
        U = hcat((U[:, i*m+1:(i+1)*m] * change for i in 0:d-1)...)
        push!(blocks, IsoBlock(U, m, d, false))
    end
    return blocks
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

function isotypic_blocks(G::LinearGroup, R::LinearReynolds{T,B}, basis;
        rng = MersenneTwister(1), components = Dict{Vector{PackedMono{B}},NTuple{4,Vector{SPoly{T,B}}}}(),
        nf = nothing) where {T,B}
    isempty(basis) && return IsoBlock[]
    G.dihedral3 === nothing || return _dihedral3_blocks(G, R, basis, components, nf)
    return _numerical_linear_blocks(G, R, basis; rng)
end

function _numerical_linear_blocks(G, R, basis; rng = MersenneTwister(1))
    Ps = _linear_action_matrices(G, R, basis)
    # The matrix action on coefficient vectors need not be orthogonal.
    # The group-averaged metric M = C'C makes C*P/C orthogonal.
    metric = sum(P -> P' * P, Ps) / length(Ps)
    C = cholesky(Symmetric(Matrix(metric)); check = false)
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
    R = ir.options[:linear_projection]::LinearReynolds{T,B}
    M = PackedMono{B}
    components = Dict{Vector{M},NTuple{4,Vector{SPoly{T,B}}}}()
    closures = Dict{Vector{M},Vector{M}}()
    reducers = Dict{Tuple{Vector{SPoly{T,B}},Vector{M}},NFReducer{T,B}}()
    blocks = Dict{Tuple{Vector{M},Union{Nothing,NFReducer{T,B}}},Vector{IsoBlock}}()
    before = Int[]
    after = Int[]
    for c in ir.conditions
        c.sense == :ge || continue
        adapted = GramBlock{B}[]
        ideal = get(c.info, :ideal, Int[])
        nf = if G.dihedral3 !== nothing && !isempty(ideal)
            gens, leads = c.equalities[ideal], c.info[:ideal_leads]
            get!(() -> NFReducer(gens, leads), reducers, (gens, leads))
        end
        for blk in c.blocks
            push!(before, length(blk.basis))
            basis = get!(() -> _linear_basis(blk.basis, R, G), closures, blk.basis)
            iblocks = get!(() -> isotypic_blocks(G, R, basis; rng, components, nf), blocks, (basis, nf))
            for ib in iblocks
                U = ib.U isa SparseMatrixCSC ? ib.U : droptol!(sparse(ib.U), 1e-13)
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
function linear_row_map(c::ConditionIR{T,B}, G::LinearGroup,
        R::LinearReynolds{S,B} = LinearReynolds(G, SPoly{T,B})) where {T,B,S}
    try
        return _linear_row_map(c, R)
    catch err
        S === QQ && rethrow()
        (err isa OverflowError || err isa InexactError) || rethrow()
        return _linear_row_map(c, LinearReynolds(G, SPoly{QQ,B}))
    end
end

function _linear_row_map(c::ConditionIR{T,B}, R::LinearReynolds{S,B}) where {T,B,S}
    P = SPoly{S,B}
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
    candidates = M[]
    for m in sort!(collect(input))
        p = reynolds(R, m)
        image[m] = nf === nothing ? p : normal_form(nf, p)
        iszero(image[m]) && continue
        # NR = NRN. When all monomials of N(m) are in the input,
        # a reducible input adds no span beyond the standard monomials.
        if nf !== nothing
            normal = normal_form(nf, m)
            !haskey(normal.terms, m) && all(mm -> mm in input, keys(normal.terms)) && continue
        end
        push!(candidates, m)
    end
    # The least pivot coordinates depend only on the span. Start with
    # the sparsest columns to limit intermediate fill and coefficient growth.
    sort!(candidates; by = m -> length(image[m]))
    pivots = _linear_pivots(image, candidates)
    rows = Dict(m => [(mm, cc) for (mm, cc) in p if mm in pivots] for (m, p) in image)
    return rows, pivots
end

function _linear_pivots(image::Dict{PackedMono{B},SPoly{T,B}}, candidates) where {T,B}
    # Widen the elimination independently of the cached projected columns.
    for S in (T, Rational{Int128}, QQ)
        try
            return _linear_pivots(image, candidates, S)
        catch err
            (S === QQ || !(err isa OverflowError || err isa InexactError)) && rethrow()
        end
    end
end

function _linear_pivots(image::Dict{PackedMono{B},SPoly{T,B}}, candidates, ::Type{S}) where {T,B,S}
    pivots = Dict{PackedMono{B},SPoly{S,B}}()
    for m in candidates
        p = T === S ? image[m] : convert_poly(SPoly{S,B}, image[m])
        polynomial_pivot!(pivots, p)
    end
    return Set(keys(pivots))
end

# Scaling commutes with the action and transports normal form by diagonal
# conjugation. A diagonal coordinate change preserves every echelon pivot.
function _rescale_linear_rows!(c::ConditionIR{T,B}, u) where {T,B}
    cache = get(c.info, :linear_row_cache, nothing)
    cache === nothing && return
    rows, pivots = cache
    M = PackedMono{B}
    grades = Dict{M,Int}()
    grade(m) = get!(() -> sum(i -> u[i], indices(m); init = 0), grades, m)
    scaled = Dict(m => [(mm, QQ(cc) * _pow2(QQ, grade(mm) - grade(m))) for (mm, cc) in col]
                  for (m, col) in rows)
    c.info[:linear_row_cache] = (scaled, pivots)
    delete!(c.info, :linear_gram_columns)
    return
end
