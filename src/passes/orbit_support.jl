# Support and Newton-basis helpers for conditions stored on orbit representatives
# (`c.info[:orbit_rows]`, see src/ir/orbit_build.jl). The support of such a
# condition is the union of the orbits of its rows; everything here works from the
# representatives without expanding that union.

is_orbit_rows(c::ConditionIR) = get(c.info, :orbit_rows, false) === true
orbit_group(c::ConditionIR) = c.info[:orbit_group]::SymGroup

"Full generic support (orbit closure of the representative rows)."
function full_support(c::ConditionIR{T,B}) where {T,B}
    S = support(c)
    is_orbit_rows(c) || return S
    G = orbit_group(c)
    w = GroupWork()
    out = Set{PackedMono{B}}()
    for r in S
        for k in eachindex(G.perms)
            push!(out, act_ps(G.perms[k], G.lifts[k], r, w)[2])
        end
    end
    return sort!(collect(out))
end

"Close a set of variable indices under the permutation image of G."
function close_vars(G::SymGroup, vars)
    s = Set{Int}(vars)
    for v in vars, p in G.perms
        v <= length(p) && push!(s, p[v])
    end
    return sort!(collect(s))
end

"Enumerate exponent vectors lows ≤ β ≤ caps over `vs` with lo ≤ |β| ≤ hi."
function _enumerate_box(::Type{PackedMono{B}}, vs, caps, lows, lo, hi) where {B}
    nv = length(vs)
    out = PackedMono{B}[]
    buf = UInt16[]
    rest_cap = reverse(cumsum(reverse(caps)))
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
    nv == 0 ? (lo <= 0 <= hi && push!(out, one(PackedMono{B}))) : rec(1, 0)
    return out
end

"""
    orbit_newton_basis(G, Sreps) -> (basis, reachable reps)

Newton half-polytope outer approximation of the orbit closure of `Sreps`
(G-invariant support), computed from the representatives: box/degree bounds are
symmetrised over variable orbits, random-weight maxima are taken over all
permuted weights, the candidate set is shrunk to a G-closed set (a candidate is
kept only if its whole orbit survives — each filter is sound and invariant),
and zero-diagonal pruning tests membership through canonicalisation.
"""
function orbit_newton_basis(G::SymGroup, S::Vector{PackedMono{B}}; nweights::Int = 12, seed::Int = 1,
        maxcands::Int = 5_000_000) where {B}
    M = PackedMono{B}
    isempty(S) && return M[], S
    w = GroupWork(); mw = MonoWork()
    Scur = S
    basis = M[]
    for _ in 1:20
        vars = Set{Int}()
        for m in Scur
            union!(vars, indices(m))
        end
        vs = close_vars(G, collect(vars))
        pos = Dict(v => i for (i, v) in enumerate(vs))
        nv = length(vs)
        maxe = zeros(Int, nv); mine = fill(typemax(Int), nv)
        dmax = 0; dmin = typemax(Int)
        for m in Scur
            seen = falses(nv)
            for (v, e) in exponents(m)
                p = pos[v]; maxe[p] = max(maxe[p], e); mine[p] = min(mine[p], e); seen[p] = true
            end
            for p in 1:nv
                seen[p] || (mine[p] = 0)
            end
            d = degree(m); dmax = max(dmax, d); dmin = min(dmin, d)
        end
        # symmetrise over variable orbits
        for perm in G.perms, v in vs
            v <= length(perm) || continue
            a, b = pos[v], get(pos, perm[v], 0)
            b == 0 && continue
            mx = max(maxe[a], maxe[b]); mn = min(mine[a], mine[b])
            maxe[a] = maxe[b] = mx; mine[a] = mine[b] = mn
        end
        changed = true
        while changed     # propagate to a fixpoint (orbits of length > 2)
            changed = false
            for perm in G.perms, v in vs
                v <= length(perm) || continue
                a, b = pos[v], get(pos, perm[v], 0)
                b == 0 && continue
                if maxe[a] != maxe[b] || mine[a] != mine[b]
                    mx = max(maxe[a], maxe[b]); mn = min(mine[a], mine[b])
                    maxe[a] = maxe[b] = mx; mine[a] = mine[b] = mn
                    changed = true
                end
            end
        end
        cands = _enumerate_box(M, vs, [e ÷ 2 for e in maxe], [cld(e, 2) for e in mine], cld(dmin, 2), dmax ÷ 2)
        length(cands) > maxcands && throw(ArgumentError("Newton basis too large ($(length(cands)) candidates)"))
        # random weights; max over the orbit closure = max over permuted weights on representatives
        rng = MersenneTwister(seed)
        keep = trues(length(cands))
        idx = [indices(m) for m in Scur]
        cidx = [indices(m) for m in cands]
        wv = zeros(Int, maximum(vs; init = 0))
        for _ in 1:nweights
            fill!(wv, 0)
            for v in vs
                wv[v] = rand(rng, -3:3)
            end
            mx = typemin(Int)
            for perm in G.perms, ix in idx
                s = 0
                for v in ix
                    s += wv[v <= length(perm) ? perm[v] : v]
                end
                mx = max(mx, s)
            end
            for (i, ix) in enumerate(cidx)
                keep[i] || continue
                s = 0
                for v in ix
                    s += wv[v]
                end
                2s > mx && (keep[i] = false)
            end
        end
        cur = Set(cands[keep])
        Sset = Set(Scur)
        insupport(m) = (r = canon(G, m, w); r[2] != 0 && r[1] in Sset)
        changed = true
        while changed
            changed = false
            # G-closed: keep β only if its whole orbit survived (sound: every filter is invariant)
            for b in collect(cur)
                for k in eachindex(G.perms)
                    if !(act_ps(G.perms[k], G.lifts[k], b, w)[2] in cur)
                        delete!(cur, b); changed = true
                        break
                    end
                end
            end
            # zero-diagonal pruning (membership of b² via its representative)
            for b in collect(cur)
                sq = monomul(b, b, mw)
                insupport(sq) && continue
                ok = false
                for a in submonos(sq)
                    a == b && continue
                    a in cur || continue
                    quotient(sq, a) in cur && (ok = true; break)
                end
                if !ok
                    delete!(cur, b); changed = true
                end
            end
        end
        basis = sort!(collect(cur))
        bset = cur
        Snew = [α for α in Scur if _reachable(α, bset)]
        length(Snew) == length(Scur) && break
        Scur = Snew
        isempty(Scur) && return M[], Scur
    end
    return basis, Scur
end
