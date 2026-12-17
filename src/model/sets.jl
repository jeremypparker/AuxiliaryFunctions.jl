# Domains for conditions.

abstract type AuxSet end

"The whole space: global SOS certificate."
struct FreeSet <: AuxSet end

"""
    BasicSet(g...; eqs = [])

{ x : g_i(x) ≥ 0, h_k(x) = 0 } with Putinar multipliers σ_i g_i (σ_i SOS) and
free polynomial multipliers λ_k h_k.
"""
struct BasicSet <: AuxSet
    ineqs::Vector{KnownPoly}
    eqs::Vector{KnownPoly}
end
BasicSet(gs::PolyLike...; eqs = KnownPoly[]) = BasicSet(KnownPoly[KnownPoly(g) for g in gs], KnownPoly[KnownPoly(h) for h in eqs])

"Euclidean ball {x : r² − |x − c|² ≥ 0}."
function Ball(vars::AbstractVector{AuxVar}, r; center = nothing)
    c = center === nothing ? zeros(Int, length(vars)) : center
    g = KnownPoly(exact(r)^2)
    for (v, ci) in zip(vars, c)
        g = g - (v - ci)^2
    end
    return BasicSet(g)
end

"Closed interval [lo, hi] for the model time variable."
struct Interval
    lo::QQ
    hi::QQ
end
Interval(lo::Number, hi::Number) = Interval(exact(lo), exact(hi))

"[lo,hi] × S: a time interval times a state set."
struct ProductSet <: AuxSet
    interval::Interval
    set::AuxSet
end
LinearAlgebra.cross(I::Interval, S::AuxSet) = ProductSet(I, S)
LinearAlgebra.cross(I::Tuple{<:Number,<:Number}, S::AuxSet) = ProductSet(Interval(I...), S)

"Localisers (g ≥ 0) and equalities (h = 0) as known polynomials; tvar is the time index."
set_generators(::FreeSet, tvar) = (KnownPoly[], KnownPoly[])
set_generators(S::BasicSet, tvar) = (copy(S.ineqs), copy(S.eqs))
function set_generators(S::ProductSet, tvar)
    tvar == 0 && throw(ArgumentError("a time interval needs a model time variable (time!)"))
    g, h = set_generators(S.set, tvar)
    t = KnownPoly(KP(mono(KMono, tvar), one(QQ)))
    push!(g, (t - KnownPoly(S.interval.lo)) * (KnownPoly(S.interval.hi) - t))
    return g, h
end
