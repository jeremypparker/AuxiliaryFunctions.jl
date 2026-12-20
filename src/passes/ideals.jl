# Pass 3: ideal normal forms (toolchain_design §5, report 14 §1).
#
# Equalities h_k = 0 of a condition are normally handled with free polynomial
# multipliers λ_k·h_k of capped degree. If the equalities form a Gröbner basis
# (here: their leading monomials in a graded order are pairwise coprime, which
# includes any single equality such as the forcing circle s² + c² = 1), the
# identity "p − σ ∈ I" is imposed instead by normal forms:
#
#     NF(p) − Σ_blocks NF(Gram products) = 0     (coefficients of standard monomials)
#
# with Gram bases restricted to standard monomials (lossless: NF(h)² ≡ h²). This
# is the same as an *unbounded*-degree multiplier, so it is weakly better than
# the capped multipliers and has fewer rows and no multiplier variables.
#
# The pass reduces the condition's rows (exact row transform, recorded in
# c.info[:row_transforms]) and marks the equalities in c.info[:ideal]; the
# lowering reduces Gram products with `ideal_reducer(c)` using the *current*
# (possibly rescaled) equalities. Diagonal scaling commutes with normal forms in a
# graded order, so the Scaling pass may run afterwards.
#
# Skipped when a non-diagonal symmetry is declared (orbit-mode lowering does not
# reduce products yet).

"""
    IdealReduce(; weights = nothing)

`weights`: optional Dict(variable index => positive integer weight) for a weighted
graded order (default all 1). E.g. for H = |p|²/2 + V(q) with quartic V, weight 2 on
p makes a p² the leading term, so normal forms are at most linear in that p.
"""
Base.@kwdef struct IdealReduce <: AbstractPass
    weights::Union{Nothing,Dict{Int,Int}} = nothing
end

# Graded order with x_n > … > x_1: compare degree, then exponents from the
# highest variable down (a larger exponent of the highest variable wins).
_wdeg(m::PackedMono, w) = w === nothing ? degree(m) : sum(get(w, v, 1) for v in indices(m); init = 0)
function _mless(a::PackedMono, b::PackedMono, w = nothing)
    da, db = _wdeg(a, w), _wdeg(b, w)
    da != db && return da < db
    ea = Dict(exponents(a)); eb = Dict(exponents(b))
    vs = sort!(collect(union(keys(ea), keys(eb))); rev = true)
    for v in vs
        x, y = get(ea, v, 0), get(eb, v, 0)
        x != y && return x < y
    end
    return false
end
leading_monomial(h::SPoly, w = nothing) = reduce((a, b) -> _mless(a, b, w) ? b : a, keys(h.terms))

_coprime(a::PackedMono, b::PackedMono) = isempty(intersect(Set(indices(a)), Set(indices(b))))

"Normal-form reducer for a Gröbner basis given by `gens` with leading monomials `leads`."
struct NFReducer{T,B}
    gens::Vector{SPoly{T,B}}
    leads::Vector{PackedMono{B}}
    cache::Dict{PackedMono{B},SPoly{T,B}}
    work::MonoWork
end
NFReducer(gens::Vector{SPoly{T,B}}, leads) where {T,B} =
    NFReducer{T,B}(gens, collect(leads), Dict{PackedMono{B},SPoly{T,B}}(), MonoWork())

"Normal form of a monomial (memoised)."
function normal_form(R::NFReducer{T,B}, m::PackedMono{B}) where {T,B}
    get(R.cache, m, nothing) !== nothing && return R.cache[m]
    k = findfirst(L -> divides(L, m), R.leads)
    local out::SPoly{T,B}
    if k === nothing
        out = SPoly{T,B}(m, one(T))
    else
        L = R.leads[k]; h = R.gens[k]
        r = quotient(m, L)
        lc = h[L]
        out = SPoly{T,B}()
        for (t, c) in h.terms
            t == L && continue
            add!(out, normal_form(R, monomul(r, t, R.work)), -c / lc)
        end
    end
    R.cache[m] = out
    return out
end
normal_form(R::NFReducer{T,B}, p::SPoly{T,B}) where {T,B} =
    (out = SPoly{T,B}(); for (m, c) in p.terms; add!(out, normal_form(R, m), c); end; out)

"Reducer for the lowering (nothing if the condition has no ideal-mode equalities)."
function ideal_reducer(c::ConditionIR{T,B}) where {T,B}
    idx = get(c.info, :ideal, nothing)
    (idx === nothing || isempty(idx)) && return nothing
    gens = [c.equalities[k] for k in idx]
    return NFReducer(gens, c.info[:ideal_leads])     # leads are unchanged by diagonal scaling
end

"(monomial, Float64, ModP) terms of NF(m); identity without a reducer."
function nf_terms(R, m::PackedMono{B}) where {B}
    R === nothing && return ((m, 1.0, one(ModP)),)
    return [(mm, Float64(cc), ModP(cc)) for (mm, cc) in normal_form(R, m).terms]
end

function run_pass!(p::IdealReduce, ir::ProblemIR{T,B}) where {T,B}
    @_timed_pass ir passname(p) begin
        done = String[]
        for c in ir.conditions
            (c.sense == :ge && !isempty(c.equalities)) || continue
            is_orbit_rows(c) && continue
            idx = Int[]; leads = PackedMono{B}[]
            for (k, h) in enumerate(c.equalities)
                iszero(h) && continue
                L = leading_monomial(h, p.weights)
                degree(L) == 0 && continue                     # constant: inconsistent, leave it
                all(L2 -> _coprime(L, L2), leads) || continue
                push!(idx, k); push!(leads, L)
            end
            isempty(idx) && continue
            R = NFReducer([c.equalities[k] for k in idx], leads)
            polys = [normal_form(R, m) for m in c.monos]
            apply_row_transform!(c, polys, (:normal_form, idx, leads))
            c.info[:ideal] = idx
            c.info[:ideal_leads] = leads
            c.info[:structured] = true
            push!(done, "$(c.name): " * join(string.(leads), ", "))
        end
        (isempty(done) ? "no equalities" : "leading monomials " * join(done, "; "), (; done))
    end
end

# ------------------------------------------------------------------ Gram bases
"""
    structured_gram_bases(c) -> (blocks, eqmults, reachable)

Gram bases for conditions marked by Homogenise / IdealReduce: per Putinar block
the monomials of total degree ≤ (D − deg g_j)/2 that

* have z-degree exactly D_z/2 in the homogeneous sphere variables (report 14's
  rectangular b(x) ⊗ z^{=s});
* have degree in the *free* variables (those in no localiser or equality)
  between ⌈min/2⌉ and ⌊max/2⌋ of the support's free degree, and (without
  localisers) lie in the half Newton polytope in the free directions: per-variable
  box and random weights supported on free variables. The equalities have weight 0
  in these directions, so for a real-radical ideal and standard-monomial bases the
  usual Newton argument applies (a top form Σ h_top² ∈ I forces h_top = 0);
* are standard monomials of the ideal (not divisible by a leading monomial).
"""
function structured_gram_bases(c::ConditionIR{T,B}; nweights::Int = 40) where {T,B}
    M = PackedMono{B}
    S = full_support(c)
    D = cert_degree(c, S)
    leads = get(c.info, :ideal_leads, M[])
    idealset = Set(get(c.info, :ideal, Int[]))
    vars = condition_vars(c)
    setvars = Set{Int}()
    for g in vcat(c.localisers, c.equalities)
        union!(setvars, variables(g))
    end
    free = [v for v in vars if !(v in setvars)]
    fset = Set(free)
    fdeg(m) = count(in(fset), indices(m))
    flo = isempty(S) ? 0 : cld(minimum(fdeg, S), 2)
    fhi = isempty(S) ? 0 : maximum(fdeg, S) ÷ 2
    hom = get(c.info, :homogeneous, nothing)
    zset = hom === nothing ? Set{Int}() : Set(hom.vars)
    zs = hom === nothing ? 0 : hom.degree ÷ 2
    caps = Dict{Int,Int}()
    weights = Tuple{Dict{Int,Int},Int,Int}[]       # (w, min_S w·α, max_S w·α), w supported on free vars
    if isempty(c.localisers) && !isempty(S)
        for v in free
            caps[v] = maximum((count(==(v), indices(m)) for m in S); init = 0) ÷ 2
        end
        rng = MersenneTwister(1)
        # Orbit blocks need a permutation-invariant basis. The exponent box
        # on full support is invariant, but individual random weights are not.
        for _ in 1:(is_orbit_rows(c) ? 0 : nweights)
            w = Dict(v => rand(rng, -3:3) for v in free)
            vals = [_weight(w, m) for m in S]
            push!(weights, (w, minimum(vals), maximum(vals)))
        end
    end
    function ok(m)
        for (w, lo, hi) in weights
            2 * _weight(w, m) > hi && return false
            2 * _weight(w, m) < lo && return false
        end
        hom === nothing || count(in(zset), indices(m)) == zs || return false
        flo <= fdeg(m) <= fhi || return false
        for (v, e) in exponents(m)
            e > get(caps, v, typemax(Int)) && return false
        end
        any(L -> divides(L, m), leads) && return false
        return true
    end
    basis(dmax) = filter(ok, monomials_of(M, vars, 0:dmax))
    blocks = GramBlock{B}[]
    b0 = basis(D ÷ 2)
    isempty(b0) || push!(blocks, GramBlock{B}(0, b0))
    for (j, g) in enumerate(c.localisers)
        dj = (D - degree(g)) ÷ 2
        dj >= 0 || continue
        bj = basis(dj)
        isempty(bj) || push!(blocks, GramBlock{B}(j, bj))
    end
    eqm = Vector{M}[]
    for (k, h) in enumerate(c.equalities)
        dk = D - degree(h)
        push!(eqm, (k in idealset || dk < 0) ? M[] : monomials_of(M, vars, 0:dk))
    end
    return blocks, eqm, α -> degree(α) <= D
end
