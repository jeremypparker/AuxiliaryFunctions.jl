# User-facing exact polynomials in model variables.
#
# `AuxVar`s are the state / time / argument variables of a model. Arithmetic on
# them builds `KnownPoly`s: exact (Rational{BigInt}) sparse polynomials, stored
# with 16-bit slots (degree ≤ 8). They are converted to the compile-time
# monomial width and coefficient type when the model is compiled.

const QQ = Rational{BigInt}
const KP = SPoly{QQ,16}
const KMono = PackedMono{16}

struct AuxVar
    index::Int
    name::String
end
Base.show(io::IO, v::AuxVar) = print(io, v.name)

struct KnownPoly
    p::KP
end
KnownPoly(v::AuxVar) = KnownPoly(KP(mono(KMono, v.index), one(QQ)))
KnownPoly(c::Number) = KnownPoly(KP(exact(c)))
KnownPoly(k::KnownPoly) = k

const PolyLike = Union{AuxVar,KnownPoly}

"Convert a number to an exact rational. Floats convert exactly (binary value)."
exact(x::Integer) = QQ(x)
exact(x::Rational) = QQ(x)
exact(x::AbstractFloat) = (isfinite(x) || throw(ArgumentError("non-finite coefficient $x")); QQ(BigFloat(x)))
exact(x::Number) = throw(ArgumentError("cannot convert $(typeof(x)) $x to an exact rational; use a Rational"))

Base.:+(a::PolyLike, b::PolyLike) = KnownPoly(KnownPoly(a).p + KnownPoly(b).p)
Base.:-(a::PolyLike, b::PolyLike) = KnownPoly(KnownPoly(a).p - KnownPoly(b).p)
Base.:*(a::PolyLike, b::PolyLike) = KnownPoly(KnownPoly(a).p * KnownPoly(b).p)
Base.:-(a::PolyLike) = KnownPoly(-KnownPoly(a).p)
Base.:+(a::PolyLike) = KnownPoly(a)
Base.:^(a::PolyLike, k::Integer) = KnownPoly(KnownPoly(a).p^k)
Base.:+(a::PolyLike, b::Number) = a + KnownPoly(b)
Base.:+(a::Number, b::PolyLike) = KnownPoly(a) + b
Base.:-(a::PolyLike, b::Number) = a - KnownPoly(b)
Base.:-(a::Number, b::PolyLike) = KnownPoly(a) - b
Base.:*(a::PolyLike, b::Number) = KnownPoly(exact(b) * KnownPoly(a).p)
Base.:*(a::Number, b::PolyLike) = b * a
Base.:/(a::PolyLike, b::Number) = KnownPoly(inv(exact(b)) * KnownPoly(a).p)
Base.://(a::PolyLike, b::Number) = a / b
Base.zero(::Type{<:PolyLike}) = KnownPoly(0)
Base.zero(::PolyLike) = KnownPoly(0)
Base.one(::Type{<:PolyLike}) = KnownPoly(1)
Base.iszero(k::KnownPoly) = iszero(k.p)
Base.:(==)(a::KnownPoly, b::KnownPoly) = a.p == b.p

degree(k::KnownPoly) = degree(k.p)
degree(v::AuxVar) = 1
variables(k::KnownPoly) = variables(k.p)
evaluate(k::KnownPoly, x::AbstractVector) = evaluate(k.p, x)
evaluate(k::KnownPoly, x::AbstractVector{<:Integer}) = evaluate(k.p, QQ.(x))
Base.show(io::IO, k::KnownPoly) = show(io, k.p)

"""
    polynomial(terms) -> KnownPoly

Build a known polynomial from `(coefficient, [var indices...])` pairs, e.g.
`polynomial([(1, [1,1]), (-3//2, [2])])` is x₁² − 3/2·x₂.
"""
function polynomial(terms)
    p = KP()
    for (c, idx) in terms
        addto!(p.terms, mono(KMono, idx...), exact(c))
    end
    return KnownPoly(p)
end
