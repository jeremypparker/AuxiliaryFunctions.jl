# Term sparsity (TSSOS; Wang, Magron & Lasserre 2021, and its extension to dynamical
# systems with unknown polynomials V, Wang, Schlosser, Korda & Magron 2023).
#
# For each condition c and Gram block b (localiser g, basis m) the *term-sparsity
# graph* on the basis has an edge β ~ γ iff some monomial of g·β·γ lies in the
# current support S(c). Its blocks (connected components, mode :block) or the
# maximal cliques of an approximately minimal chordal extension (mode :chordal)
# become the new Gram blocks; S(c) then grows by every product inside a block and
# the graph is rebuilt ("support extension"), for `steps` steps or to stabilisation.
#
# Unknown polynomials. The rows of c depend on the reduced decisions z (the
# coefficients of V, multipliers, scalars). Two treatments:
#
#   unknowns = :restrict (default; the joint iteration). A reduced decision z_j is
#     *kept* once its column touches the current support of some condition; its
#     whole column support is then added to S of every condition (repeated to a
#     fixpoint before each graph is built). Decisions never kept are fixed to 0
#     (reparametrize!). Decisions that reach a JuMP scalar are
#     always kept, as is the constant column.
#   unknowns = :generic. Every decision is kept from the start (S₀ ⊇ the generic
#     support of the condition): plain TSSOS on the generic support.
#
# S₀(c) = supp(constant column) ∪ supp(kept columns) ∪ supp(g_b·β²) for every block
# basis element β ∪ supp(h_k·λ_k) (free equality multipliers stay dense). Products are
# taken modulo the ideal (normal forms) for IdealReduce conditions.
#
# Guarantee (mode :block, either treatment). Every step is a restriction of the
# input problem (fewer decisions, a block-diagonal Gram matrix), so every bound is a
# valid bound and no better than the input's. At stabilisation (no new support, no new
# decision) the optimum is *equal* to that of the input problem: rows outside S∞
# receive only off-block Gram entries and the columns of dropped decisions, rows
# inside S∞ only in-block entries and kept columns, so from any feasible point of the
# input problem, zeroing the dropped decisions and the off-block entries (the
# block-diagonal part of a PSD matrix is PSD) gives a feasible point of the sparse
# problem with the same kept decisions — in particular the same objective, which
# depends on JuMP scalars only. In :block mode the steps are monotone (support, kept
# decisions and blocks only grow), so the bound improves monotonically with `steps`.
# Mode :chordal is lossy (cliques of a chordal extension, not the PSD-completable
# pattern of the full blocks) and not monotone in general.

"""
    TermSparsity(; mode = :block, steps = nothing, unknowns = :restrict, maxsteps = 50)

Opt-in term-sparsity pass (TSSOS). Not in `default_passes()`; insert it after
`SignBlocks` and before `Scaling`/`ForcedZeros`:

```julia
set_passes!(m, [CheckSymmetry(), Homogenise(), IdealReduce(), Cancellation(), GramBasis(),
                SymmetryBlocks(), SignBlocks(), TermSparsity(mode = :chordal, steps = 1),
                Scaling(), ForcedZeros(), ParamFaces()])
```

* `mode = :block`: connected components of the term-sparsity graph. With `steps =
  nothing` (iterate to stabilisation) the bound equals that of the dense problem
  (exact); with a finite `steps` it is a valid, possibly weaker bound.
* `mode = :chordal`: maximal cliques of an approximately minimal (minimum-degree)
  chordal extension; overlapping clique blocks. **Lossy**: a valid bound, possibly
  weaker than the dense one, also at stabilisation.
* `steps`: number of support-extension steps (`nothing` = until stabilisation, at most `maxsteps`).
* `unknowns = :restrict`: the supports of the unknown polynomials (V, multipliers) are
  iterated jointly with the graph and unused coefficients are fixed to zero;
  `:generic` keeps the full ansatz and uses the generic support.

Unsupported: symmetry-adapted blocks / orbit-representative rows (non-diagonal
symmetries) and forced-zero face blocks; the pass throws an `ArgumentError` for those.
"""
Base.@kwdef struct TermSparsity <: AbstractPass
    mode::Symbol = :block
    steps::Union{Nothing,Int} = nothing
    unknowns::Symbol = :restrict
    maxsteps::Int = 50
    function TermSparsity(mode, steps, unknowns, maxsteps)
        mode in (:block, :chordal) || throw(ArgumentError("TermSparsity: mode must be :block or :chordal"))
        unknowns in (:restrict, :generic) || throw(ArgumentError("TermSparsity: unknowns must be :restrict or :generic"))
        steps === nothing || steps >= 1 || throw(ArgumentError("TermSparsity: steps must be ≥ 1 or nothing"))
        return new(mode, steps, unknowns, maxsteps)
    end
end

# ------------------------------------------------------------------ graphs

"""
    ts_components(n, adj) -> Vector{Vector{Int}}

Connected components (sorted vertex lists) of the graph on 1:n with adjacency lists `adj`.
"""
function ts_components(n::Int, adj::Vector{Vector{Int}})
    comp = zeros(Int, n)
    out = Vector{Int}[]
    for s in 1:n
        comp[s] == 0 || continue
        push!(out, Int[])
        k = length(out)
        stack = [s]; comp[s] = k
        while !isempty(stack)
            v = pop!(stack)
            push!(out[k], v)
            for u in adj[v]
                comp[u] == 0 || continue
                comp[u] = k; push!(stack, u)
            end
        end
        sort!(out[k])
    end
    return out
end

"""
    chordal_cliques(n, adj) -> Vector{Vector{Int}}

Maximal cliques of an approximately minimal chordal extension of the graph on 1:n
(greedy minimum-degree elimination; the elimination cliques C_v = {v} ∪ later
neighbours, with non-maximal ones removed by the parent rule of a perfect
elimination ordering). Every edge of the graph lies in some clique.
"""
function chordal_cliques(n::Int, adj::Vector{Vector{Int}})
    nb = [Set{Int}(a) for a in adj]
    for v in 1:n
        delete!(nb[v], v)
    end
    elim = falses(n)
    order = Int[]
    cl = Vector{Vector{Int}}(undef, n)
    # simple min-degree with a lazy scan (graphs here have at most a few thousand vertices)
    for _ in 1:n
        best = 0; bd = typemax(Int)
        for v in 1:n
            elim[v] && continue
            d = length(nb[v])
            d < bd && (bd = d; best = v)
        end
        v = best
        N = collect(nb[v])
        cl[v] = sort!(push!(copy(N), v))
        for a in N                                  # fill in: N becomes a clique
            for b in N
                a == b || push!(nb[a], b)
            end
            delete!(nb[a], v)
        end
        elim[v] = true
        push!(order, v)
    end
    pos = zeros(Int, n)
    pos[order] .= 1:n
    maximal = trues(n)
    for v in order
        later = [u for u in cl[v] if u != v]
        isempty(later) && continue
        p = later[argmin([pos[u] for u in later])]  # parent: first eliminated later neighbour
        length(cl[p]) == length(cl[v]) - 1 && (maximal[p] = false)   # C_p ⊂ C_v
    end
    return [cl[v] for v in order if maximal[v]]
end

# ------------------------------------------------------------------ the pass

# products g·β·γ (normal forms modulo ideal-mode equalities)
struct _TSProd{T,B}
    g::Union{Nothing,Vector{PackedMono{B}}}
    nfr::Any
    work::MonoWork
end
function _ts_prods(P::_TSProd{T,B}, a::PackedMono{B}, b::PackedMono{B}) where {T,B}
    ab = monomul(a, b, P.work)
    ms = P.g === nothing ? (ab,) : (monomul(γ, ab, P.work) for γ in P.g)
    P.nfr === nothing && return collect(ms)
    out = PackedMono{B}[]
    for m in ms
        append!(out, keys(normal_form(P.nfr, m).terms))
    end
    return out
end

function _ts_check(c::ConditionIR)
    is_orbit_rows(c) && throw(ArgumentError("TermSparsity: condition $(c.name) uses orbit-representative rows " *
        "(a non-diagonal symmetry is declared); term sparsity is not supported there. Drop the symmetry or the pass."))
    haskey(c.info, :orbit_gens) && throw(ArgumentError("TermSparsity: condition $(c.name) is symmetry-adapted (orbit mode); not supported."))
    any(b -> b.U !== nothing, c.blocks) && throw(ArgumentError("TermSparsity: condition $(c.name) has symmetry-adapted " *
        "(SymmetryBlocks/Wedderburn) blocks; term sparsity is not supported on them."))
    any(b -> b.F !== nothing, c.blocks) && throw(ArgumentError("TermSparsity: condition $(c.name) has forced-zero face " *
        "blocks; run TermSparsity before ForcedZeros."))
    return nothing
end

function run_pass!(p::TermSparsity, ir::ProblemIR{T,B}) where {T,B}
    t0 = time_ns()
    M = PackedMono{B}
    for c in ir.conditions
        _ts_check(c)
    end
    nz = nreduced(ir)
    nc = length(ir.conditions)
    # ---- column supports per condition (reduced decision j ↦ row monomials), and row ↦ decisions
    colsupp = [Vector{Vector{M}}(undef, nz + 1) for _ in 1:nc]
    rowdecs = [Dict{M,Vector{Int}}() for _ in 1:nc]
    for (ci, c) in enumerate(ir.conditions)
        cols = [Set{Int}() for _ in 1:nz+1]
        for A in (c.A, param_matrix(c))
            A === nothing && continue
            rv = rowvals(A)
            for j in 1:size(A, 2), k in nzrange(A, j)
                push!(cols[j], rv[k])
            end
        end
        for j in 1:nz+1
            colsupp[ci][j] = [c.monos[r] for r in sort!(collect(cols[j]))]
            j == 1 && continue
            for m in colsupp[ci][j]
                push!(get!(() -> Int[], rowdecs[ci], m), j)
            end
        end
    end
    # ---- decisions that must be kept: reaching a JuMP scalar (objective, user constraints, couplings)
    kept = falses(nz + 1); kept[1] = true
    Ht = sparse(transpose(ir.H))
    for i in 1:size(ir.H, 1)
        ir.dec.kind[i] == :scalar || continue
        for k in nzrange(Ht, i)
            kept[rowvals(Ht)[k]] = true
        end
    end
    if p.unknowns == :generic
        kept .= true
    end
    nforced = count(kept) - 1
    # ---- supports
    S = [Set{M}() for _ in 1:nc]
    pending = Set{Int}()                 # decisions touched by the support, not yet kept
    function addS!(ci, m)
        m in S[ci] && return false
        push!(S[ci], m)
        for j in get(rowdecs[ci], m, ())
            kept[j] || push!(pending, j)
        end
        return true
    end
    function keep!(j)
        kept[j] = true
        for ci in 1:nc, m in colsupp[ci][j]
            addS!(ci, m)
        end
    end
    prodf = Vector{Vector{_TSProd{T,B}}}(undef, nc)
    for (ci, c) in enumerate(ir.conditions)
        nfr = ideal_reducer(c)
        prodf[ci] = [_TSProd{T,B}(b.localiser == 0 ? nothing : collect(keys(c.localisers[b.localiser].terms)), nfr, MonoWork())
                     for b in c.blocks]
        # free equality multipliers stay dense: their products are data
        w = MonoWork()
        for (k, basis) in enumerate(c.eqmults), β in basis, (γ, _) in c.equalities[k].terms
            addS!(ci, monomul(γ, β, w))
        end
        for (bi, b) in enumerate(c.blocks), β in b.basis
            for m in _ts_prods(prodf[ci][bi], β, β)
                addS!(ci, m)
            end
        end
    end
    for j in 1:nz+1
        kept[j] && (kept[j] = false; keep!(j))
    end
    # ---- iterate: keep touched decisions, build graphs, extend supports
    before = [blocksize(b) for c in ir.conditions for b in c.blocks]
    newblocks = [Vector{Vector{Int}}[] for _ in 1:nc]     # per condition, per input block: vertex sets
    maxk = p.steps === nothing ? p.maxsteps : p.steps
    step = 0; stable = false
    while step < maxk
        step += 1
        # close the support under the unknowns: keep every decision touching it (to a fixpoint)
        while !isempty(pending)
            j = pop!(pending)
            kept[j] || keep!(j)
        end
        grew = false
        for (ci, c) in enumerate(ir.conditions)
            newblocks[ci] = Vector{Vector{Int}}[]
            for (bi, b) in enumerate(c.blocks)
                bas = b.basis
                n = length(bas)
                adj = [Int[] for _ in 1:n]
                P = prodf[ci][bi]
                for a in 1:n, bb in a+1:n
                    if any(in(S[ci]), _ts_prods(P, bas[a], bas[bb]))
                        push!(adj[a], bb); push!(adj[bb], a)
                    end
                end
                parts = p.mode == :block ? ts_components(n, adj) : chordal_cliques(n, adj)
                push!(newblocks[ci], parts)
                for part in parts, ia in eachindex(part), ib in ia:length(part)
                    for m in _ts_prods(P, bas[part[ia]], bas[part[ib]])
                        addS!(ci, m) && (grew = true)
                    end
                end
            end
        end
        if !grew && isempty(pending)
            stable = true
            break
        end
    end
    # ---- apply: new blocks, dropped decisions
    after = Int[]
    for (ci, c) in enumerate(ir.conditions)
        isempty(c.blocks) && continue
        nb = GramBlock{B}[]
        for (bi, b) in enumerate(c.blocks), part in newblocks[ci][bi]
            push!(nb, GramBlock{B}(b.localiser, b.basis[part]))
        end
        c.blocks = nb
        append!(after, length(x.basis) for x in nb)
        c.info[:term_sparsity] = (mode = p.mode, steps = step, stable = stable)
    end
    keepcols = findall(kept)
    ndropped = nz + 1 - length(keepcols)
    if ndropped > 0
        K = sparse(keepcols, 1:length(keepcols), ones(T, length(keepcols)), nz + 1, length(keepcols))
        reparametrize!(ir, K)
    end
    # chordal cliques that do not overlap are whole components (a connected chordal graph with
    # several maximal cliques has nonempty separators), i.e. the block closure itself
    disjoint = all(allunique(reduce(vcat, parts; init = Int[])) for nbs in newblocks for parts in nbs)
    exact = stable && (p.mode == :block || disjoint)
    lossy = !exact
    tag = exact ? "exact (block closure stabilised$(p.mode == :chordal ? "; cliques = components" : ""))" :
          p.mode == :chordal ? "LOSSY (chordal cliques; valid bound, possibly weaker)" :
          "LOSSY (block closure not stabilised after $step steps; valid bound, possibly weaker)"
    summary = "$(p.mode), $step step(s)$(stable ? ", stable" : ""), unknowns $(p.unknowns): " *
              "$(summarize_blocks(before)) → $(summarize_blocks(after)); $ndropped of $nz decisions fixed to 0 " *
              "($nforced forced); " * tag
    log!(ir, passname(p), (time_ns() - t0) / 1e9, summary; mode = p.mode, steps = step, stable, exact, lossy,
        before, after, dropped = ndropped, unknowns = p.unknowns)
    return nothing
end

"Names of logged passes that declared themselves lossy (`lossy = true` in their log data)."
lossy_passes(ir::ProblemIR) = [r.pass for r in ir.log if get(r.data, :lossy, false) === true]
