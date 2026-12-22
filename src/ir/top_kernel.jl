# A necessary condition on the leading form, before building any ansatz table.

"Maximum degree in the state variables, with -1 for the zero polynomial."
function _state_degree(p::SPoly{T,B}, n::Int) where {T,B}
    mask = slotmask(PackedMono{B})
    d = -1
    for m in keys(p.terms)
        bits = m.bits
        k = 0
        while bits != 0 && (bits & mask) <= n
            k += 1
            bits >>= B
        end
        d = max(d, k)
    end
    return d
end

function _top_domain(c, ctx)
    c.set isa FreeSet && return true
    # A nonempty sphere cylinder contains every state ray at a fixed fibre point.
    c.set isa BasicSet && isempty(c.set.ineqs) || return false
    isempty(c.set.eqs) && return true
    length(c.set.eqs) == 1 || return false
    z = sphere_vars(kp(ctx, only(c.set.eqs).p))
    return z !== nothing && all(i -> ctx.prob.nstates < i <= length(ctx.prob.vars), z)
end

"Find a nonzero constant multiple of Lie(V) plus only known and scalar columns."
function _top_witness(c, ctx::BuildCtx{T}) where {T}
    c.spec.sense == :ge && _top_domain(c, ctx) || return nothing
    n = ctx.prob.nstates
    base = linearize(ctx, c.spec.expr)
    d = max(_state_degree(base.constant, n), maximum(p -> _state_degree(p, n), values(base.scalars); init = -1))
    f = 0
    a = zero(T)
    for (q, ops, id) in base.funterms
        iszero(q) && continue
        length(ops) == 1 && only(ops) isa LieKernel && degree(q) == 0 || return nothing
        f in (0, id) || return nothing
        f = id
        a += first(values(q.terms))
    end
    iszero(a) && return nothing
    if c.parametric !== nothing
        slope = linearize(ctx, c.parametric)
        all(term -> iszero(term[1]), slope.funterms) || return nothing
        d = max(d, _state_degree(slope.constant, n),
                maximum(p -> _state_degree(p, n), values(slope.scalars); init = -1))
    end
    return (f, d)
end

function _top_field(dyn, ::Type{T}, ::Type{M}) where {T,B,M<:PackedMono{B}}
    n = nstates(dyn)
    fs = [convert_poly(SPoly{T,B}, component(dyn, i)) for i in 1:n]
    r = maximum(degree, fs; init = 0)
    lower = -1
    rows = [Pair{M,T}[] for _ in 1:n]
    for i in 1:n, (m, a) in fs[i].terms
        # The ray test scales states only. Reject cross-dependence in the
        # supplied state field (the public constructors take local indices).
        (isconstant(m) || m.bits >> (B * (degree(m) - 1)) <= n) || return nothing
        if degree(m) == r
            push!(rows[i], m => a)
        else
            lower = max(lower, degree(m))
        end
    end
    if r == 2
        ptr = [1]; js = UInt16[]; ks = UInt16[]; bs = T[]
        for row in rows
            for (m, a) in row
                push!(js, UInt16(m.bits & slotmask(M)))
                push!(ks, UInt16(m.bits >> B))
                push!(bs, a)
            end
            push!(ptr, length(bs) + 1)
        end
        kernel = QuadKernel{T}(n, zeros(T, n), ones(Int, n + 1), UInt16[], T[], ptr, js, ks, bs)
    else
        kernel = PolyKernel{T,B}(n, rows, r)
    end
    return rows, kernel, r, lower
end

"Tangency and zero divergence imply zero integral of every Lie derivative on the unit ball."
function _conservative_top(rows::Vector{Vector{Pair{M,T}}}) where {M<:PackedMono,T}
    w = MonoWork()
    radial = Dict{M,T}()
    divergence = Dict{M,T}()
    for (i, row) in enumerate(rows), (m, a) in row
        addto!(radial, monomul(m, mono(M, i), w), a)
        diff_mono!(divergence, i, m, a, w)
    end
    return isempty(radial) && isempty(divergence)
end

# Reverse incidence for a quadratic input. A degree-r+1 output beta can
# be produced by x_i*x_j only if beta/x_j occurs in field component i.
# A structural singleton is sufficient; cancellations among reverse terms
# can only give additional singleton rows, which the sparse solve can see.
function _top_reverse(rows::Vector{Vector{Pair{M,T}}}, allowed) where {M,T}
    out = Dict{M,Vector{Int}}()
    for (i, row) in enumerate(rows)
        allowed[i] || continue
        for (m, _) in row
            push!(get!(() -> Int[], out, m), i)
        end
    end
    return out
end

function _top_singleton(beta::PackedMono{B}, input, reverse, allowed) where {B}
    M = PackedMono{B}
    mask = slotmask(M)
    b = beta.bits
    shift = 0
    while b != 0
        j = Int(b & mask)
        b >>= B
        g = M((b << shift) | (beta.bits & ((one(b) << shift) - one(b))))
        if j <= length(allowed) && allowed[j]
            components = get(reverse, g, nothing)
            if components !== nothing
                for i in components
                    lo, hi = minmax(i, j)
                    M((UInt128(hi) << B) | UInt128(lo)) == input || return false
                end
            end
        end
        shift += B
    end
    return true
end

"One unsigned generator cycling through the whole variable set."
function _transitive_cycle(G, vars)
    length(G.gens) == 1 || return false
    g = only(G.gens)
    return all(isone, g.sign) && length(G.perms) == length(vars) &&
           length(vars) == G.nvars && all(p -> p[1] != 1, @view(G.perms[2:end]))
end

function _top_representatives(cache::CanonCache{B}, vars, d) where {B}
    M = PackedMono{B}
    if _transitive_cycle(cache.G, vars)
        # Every orbit has a translate divisible by x_1. Avoid the full
        # monomial list and avoid orbit searches on all its translates.
        w = MonoWork()
        x = mono(M, 1)
        return sort!(collect(Set(first(canon!(cache, monomul(x, m, w)))
                                 for m in monomials_of(M, vars, d-1:d-1))))
    end
    return filter!(m -> isrep(cache, m), monomials_of(M, vars, d:d))
end

function _top_sparse_kernel(A)
    # Column 1 is unused. The shared affine-kernel routine uses this column
    # to encode the constant; remove it from the returned homogeneous basis.
    # The modular pivots certify a lower bound on rank over Q. The free
    # coordinates of the exactly verified lift form an identity submatrix.
    K = try
        exact_kernel(A; maxwork = 12_000_000)
    catch e
        e isa DivideError || rethrow()
        nothing
    end
    K === nothing && return nothing
    return K[2:end, 2:end]
end

function _top_basis(rows::Vector{Vector{Pair{M,T}}}, kernel, vars, d, G) where {T,B,M<:PackedMono{B}}
    allowed = falses(length(rows)); allowed[vars] .= true
    nraw = binomial(big(length(vars)) + d - 1, d)
    nraw > (G === nothing && d == 2 ? 12_000_000 : 1_000_000) && return nothing
    reverse = G === nothing && d == 2 ? _top_reverse(rows, allowed) : nothing
    if G === nothing
        # Bound the number of emitted terms, counting all possible derivatives.
        nterms = sum(i -> length(rows[i]), vars; init = 0)
        nterms * binomial(big(length(vars)) + d - 2, d - 1) > 120_000_000 && return nothing
    end
    cache = G === nothing ? nothing : CanonCache{B}(G)
    reps = cache === nothing ? nothing : _top_representatives(cache, vars, d)
    before = reps === nothing ? Int(nraw) : length(reps)
    col = Dict{M,T}(); projected = Dict{M,T}(); ids = Dict{M,Int}()
    kept = M[]
    I = Int[]; J = Int[]; A = T[]
    w = MonoWork()
    function emit!(m)
        empty!(col)
        lie_mono!(col, kernel, m, one(T), w)
        if reverse !== nothing && any(beta -> _top_singleton(beta, m, reverse, allowed), keys(col))
            # Distinct discarded columns have distinct witness rows. The
            # rows are identically zero on all surviving columns.
            return true
        end
        # Use Reynolds images of the seed monomials as input coordinates.
        # A row is its signed orbit sum, omitting the common 1/orbit_size.
        final = col
        if cache !== nothing
            empty!(projected)
            for (beta, a) in col
                rep, s, _ = canon!(cache, beta)
                s == 0 || addto!(projected, rep, s == 1 ? a : -a)
            end
            final = projected
        end
        length(A) + length(final) > 6_000_000 && return false
        push!(kept, m)
        j = length(kept) + 1
        for (beta, a) in final
            push!(I, get!(() -> length(ids) + 1, ids, beta))
            push!(J, j); push!(A, a)
        end
        return true
    end
    if reps !== nothing
        for m in reps
            emit!(m) || return nothing
        end
    elseif d == 2
        for (j, hi) in enumerate(vars), i in 1:j
            m = M((UInt128(hi) << B) | UInt128(vars[i]))
            emit!(m) || return nothing
        end
    else
        for m in monomials_of(M, vars, d:d)
            emit!(m) || return nothing
        end
    end
    if isempty(A) && length(kept) == before
        return (; basis = SPoly{T,B}[], rank = 0, nullity = before, singleton_pivots = 0)
    end
    K = _top_sparse_kernel(sparse(I, J, A, length(ids), length(kept) + 1))
    K === nothing && return nothing
    rank = before - size(K, 2)
    basis = SPoly{T,B}[]
    if rank > 0
        ow = GroupWork()
        orbits = Dict{M,SPoly{T,B}}()
        for j in axes(K, 2)
            p = SPoly{T,B}()
            for k in nzrange(K, j)
                m = kept[rowvals(K)[k]]
                a = nonzeros(K)[k]
                if cache === nothing
                    addto!(p.terms, m, a)
                else
                    q = get!(() -> orbit_sum(G, m, T, ow), orbits, m)
                    _, _, o = canon!(cache, m)
                    add!(p, q, a / convert(T, o))
                end
            end
            # Normalise the polynomial (also removes common orbit-size factors).
            push!(basis, inv(p[minimum(keys(p.terms))]) * p)
        end
    end
    return (; basis, rank, nullity = size(K, 2), singleton_pivots = before - length(kept))
end

function _top_tables(ctx::BuildCtx{T,B}, G, eligible) where {T,B}
    p = ctx.prob
    tables = Dict{Int,ElementTable{T,B}}()
    kernels = NamedTuple[]
    reason = "no eligible global Lie condition"
    eligible || return tables, kernels, "unsupported coefficient type or symmetry"
    margin_variable(p) === nothing || return tables, kernels, "Gram margin can be negative"
    p.dynamics === nothing && return tables, kernels, "no dynamics"
    p.dynamics isa Union{QuadraticDynamics,PolyDynamics} || return tables, kernels, "unsupported dynamics"
    any(f -> f.ansatz isa PolyAnsatz, p.functions) || return tables, kernels, "no monomial ansatz"
    witnesses = Dict{Int,Tuple{Int,String}}()
    for c in p.conditions
        w = _top_witness(c, ctx)
        w === nothing && continue
        f, d = w
        d < first(get(witnesses, f, (typemax(Int), ""))) && (witnesses[f] = (d, c.name))
    end
    isempty(witnesses) && return tables, kernels, reason
    field = _top_field(p.dynamics, T, PackedMono{B})
    field === nothing && return tables, kernels, "state field uses additional variables"
    rows, kernel, r, lower = field
    r > 0 || return tables, kernels, "constant dynamics"
    conservative = nothing
    failure = nothing
    for (id, (floor_degree, name)) in sort!(collect(witnesses); by = first)
        f = p.functions[id]
        a = f.ansatz
        a isa PolyAnsatz && !isempty(a.vars) && all(i -> 1 <= i <= p.nstates, a.vars) || continue
        if G !== nothing
            s = Set(a.vars)
            all(g -> all(i -> i > length(g.perm) || g.perm[i] in s, s), G.gens) || continue
        end
        removed = Int[]
        basis = SPoly{T,B}[]
        for d in Iterators.reverse(a.degs)
            d > 0 || break
            D = d + r - 1
            D > floor_degree || break
            if iseven(D)
                conservative === nothing &&
                    (conservative = r < maxdegree(PackedMono{B}) && _conservative_top(rows))
                conservative || break
            end
            k = _top_basis(rows, kernel, a.vars, d, G)
            if k === nothing
                failure = "top map exceeded budget or exact kernel verification failed"
                break
            end
            push!(kernels, (; function_name = f.name, condition = name, degree = d, residual_degree = D,
                proof = isodd(D) ? :odd : :conservative, k.rank, k.nullity, k.singleton_pivots,
                orbit_coordinates = G !== nothing))
            if k.rank > 0
                push!(removed, d)
                append!(basis, k.basis)
            end
            if k.nullity > 0 && lower >= 0
                floor_degree = max(floor_degree, d + lower - 1)
            end
        end
        isempty(removed) && continue
        tab = ansatz_elements(PolyAnsatz(a.vars, setdiff(a.degs, removed)), T, PackedMono{B}, p.interval)
        for q in basis
            push!(tab.atoms, q)
            push!(tab.elements, [length(tab.atoms)])
        end
        tables[id] = tab
    end
    reason = isempty(kernels) ? something(failure, "no eligible isolated odd or conservative leading form") : failure
    return tables, kernels, reason
end
