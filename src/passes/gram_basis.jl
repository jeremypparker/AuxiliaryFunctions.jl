# Gram bases: Newton half-polytope (free conditions) or full Putinar bases.

using Random: MersenneTwister

"Is the condition a free (global) SOS condition?"
isfree(c::ConditionIR) = isempty(c.localisers) && isempty(c.equalities)

"Certificate degree D of a condition with localisers (automatic: even ceiling)."
function cert_degree(c::ConditionIR, S)
    c.degree > 0 && return c.degree
    d = maximum(degree, S; init = 0)
    for g in c.localisers
        d = max(d, degree(g))
    end
    for h in c.equalities
        d = max(d, degree(h))
    end
    return _evenceil(d)
end

"""
Monomials β in `vars` with 2β inside the outer box/degree bounds of the
support's Newton polytope, generated with per-variable caps.
"""
function _newton_candidates(::Type{PackedMono{B}}, S::Vector{PackedMono{B}}) where {B}
    vars = Set{Int}()
    for m in S
        union!(vars, indices(m))
    end
    vs = sort!(collect(vars))
    pos = Dict(v => i for (i, v) in enumerate(vs))
    nv = length(vs)
    maxe = zeros(Int, nv); mine = fill(typemax(Int), nv)
    dmax = 0; dmin = typemax(Int)
    for m in S
        ex = exponents(m)
        seen = falses(nv)
        for (v, e) in ex
            p = pos[v]
            maxe[p] = max(maxe[p], e); mine[p] = min(mine[p], e); seen[p] = true
        end
        for p in 1:nv
            seen[p] || (mine[p] = 0)
        end
        d = degree(m)
        dmax = max(dmax, d); dmin = min(dmin, d)
    end
    isempty(S) && return PackedMono{B}[]
    hi = dmax ÷ 2; lo = cld(dmin, 2)
    caps = [maxe[p] ÷ 2 for p in 1:nv]
    lows = [cld(mine[p], 2) for p in 1:nv]
    out = PackedMono{B}[]
    buf = UInt16[]
    # enumerate exponent vectors with lows ≤ β ≤ caps and lo ≤ |β| ≤ hi
    rest_cap = reverse(cumsum(reverse(caps)))   # max achievable degree from position p on
    rest_low = reverse(cumsum(reverse(lows)))
    function rec(p, d)
        if p > nv
            lo <= d <= hi && push!(out, pack(PackedMono{B}, buf, length(buf)))
            return
        end
        d + rest_cap[p] < lo && return
        d + rest_low[p] > hi && return
        for e in lows[p]:caps[p]
            d + e > hi && break
            for _ in 1:e
                push!(buf, UInt16(vs[p]))
            end
            rec(p + 1, d + e)
            for _ in 1:e
                pop!(buf)
            end
        end
    end
    rec(1, 0)
    return out
end

function _weight(w::Dict{Int,Int}, m::PackedMono)
    s = 0
    for v in indices(m)
        s += get(w, v, 0)
    end
    return s
end

"Random-weight half-polytope filter: keep β with 2 w·β ≤ max_S w·α for every w."
function _weight_filter(cands, S; nweights::Int = 12, seed::Int = 1)
    isempty(cands) && return cands
    vars = Set{Int}()
    for m in S
        union!(vars, indices(m))
    end
    vs = sort!(collect(vars))
    rng = MersenneTwister(seed)
    keep = trues(length(cands))
    for _ in 1:nweights
        w = Dict(v => rand(rng, -3:3) for v in vs)
        mx = maximum(m -> _weight(w, m), S)
        for (i, b) in enumerate(cands)
            keep[i] || continue
            2 * _weight(w, b) > mx && (keep[i] = false)
        end
    end
    return cands[keep]
end

"Can α be written as a·b with a, b ∈ basis?"
function _reachable(α::PackedMono{B}, basis::Set{PackedMono{B}}) where {B}
    for a in submonos(α)
        a in basis || continue
        quotient(α, a) in basis && return true
    end
    return false
end

"Zero-diagonal pruning: drop β whose square is neither in S nor a product of two distinct basis elements."
function _prune_diagonal(basis::Vector{PackedMono{B}}, Sset::Set{PackedMono{B}}) where {B}
    w = MonoWork()
    cur = Set(basis)
    changed = true
    while changed
        changed = false
        for b in collect(cur)
            sq = monomul(b, b, w)
            sq in Sset && continue
            ok = false
            for a in submonos(sq)
                a == b && continue
                a in cur || continue
                quotient(sq, a) in cur && (ok = true; break)
            end
            if !ok
                delete!(cur, b)
                changed = true
            end
        end
    end
    return sort!(collect(cur))
end

"""
    newton_basis(S) -> basis

Outer approximation of the half Newton polytope of the support S (sound: never
drops a monomial that can appear in a Gram decomposition), iterated with
zero-diagonal pruning and with removal of support rows no product can reach.
"""
function newton_basis(::Type{PackedMono{B}}, S::Vector{PackedMono{B}}; maxcands::Int = 5_000_000) where {B}
    isempty(S) && return PackedMono{B}[], S
    Scur = S
    basis = PackedMono{B}[]
    for _ in 1:20
        cands = _newton_candidates(PackedMono{B}, Scur)
        length(cands) > maxcands && throw(ArgumentError("Newton basis too large ($(length(cands)) candidates)"))
        cands = _weight_filter(cands, Scur)
        basis = _prune_diagonal(cands, Set(Scur))
        bset = Set(basis)
        Snew = [α for α in Scur if _reachable(α, bset)]
        length(Snew) == length(Scur) && break
        Scur = Snew
        isempty(Scur) && return PackedMono{B}[], Scur
    end
    return basis, Scur
end

"""
    gram_bases(c) -> (blocks, eqmults, reachable::Function)

Candidate certificate structure for a :ge condition from its current support.
"""
function gram_bases(c::ConditionIR{T,B}) where {T,B}
    get(c.info, :structured, false) && return structured_gram_bases(c)   # passes/ideals.jl
    M = PackedMono{B}
    S = support(c)
    if isfree(c)
        # a user degree cap D (condition!(…; degree = D)) restricts σ to degree ≤ D: rows above D are
        # then unreachable, i.e. exact linear constraints for Cancellation (a modelling choice, not a pass)
        c.degree > 0 && (S = filter(α -> degree(α) <= c.degree, S))
        basis, Sreach = is_orbit_rows(c) ? orbit_newton_basis(orbit_group(c), S) : newton_basis(M, S)
        blocks = isempty(basis) ? GramBlock{B}[] : [GramBlock{B}(0, basis)]
        bset = Set(basis)
        return blocks, Vector{M}[], α -> _reachable(α, bset)
    end
    D = cert_degree(c, S)
    vars = condition_vars(c)
    blocks = GramBlock{B}[GramBlock{B}(0, monomials_of(M, vars, 0:D÷2))]
    for (j, g) in enumerate(c.localisers)
        dj = (D - degree(g)) ÷ 2
        dj >= 0 && push!(blocks, GramBlock{B}(j, monomials_of(M, vars, 0:dj)))
    end
    eqm = Vector{M}[]
    for h in c.equalities
        dk = D - degree(h)
        push!(eqm, dk >= 0 ? monomials_of(M, vars, 0:dk) : M[])
    end
    return blocks, eqm, α -> degree(α) <= D
end

"Pass: set the Gram bases of every :ge condition."
struct GramBasis <: AbstractPass end

function run_pass!(p::GramBasis, ir::ProblemIR)
    @_timed_pass ir passname(p) begin
        sizes = Int[]
        for c in ir.conditions
            c.sense == :ge || continue
            blocks, eqm, _ = gram_bases(c)
            c.blocks = blocks
            c.eqmults = eqm
            append!(sizes, length(b.basis) for b in blocks)
        end
        ("blocks " * summarize_blocks(sizes), (; sizes))
    end
end
