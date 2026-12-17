# Arithmetic modulo the Mersenne prime p = 2^61 - 1.
#
# Used wherever the compiler decides *structure* (ranks, kernels, dependent
# rows): mod-p rank is a lower bound on rational rank, and every kernel found
# mod p is lifted by rational reconstruction and re-checked exactly.

const MODP = (UInt64(1) << 61) - UInt64(1)

struct ModP <: Number
    v::UInt64                 # canonical representative in [0, p)
    ModP(v::UInt64, ::Val{:raw}) = new(v)
end

@inline function _redp(x::UInt128)
    lo = UInt64(x & UInt128(MODP))
    hi = UInt64(x >> 61)
    s = lo + hi                       # < 2^62
    s = (s & MODP) + (s >> 61)
    return s >= MODP ? s - MODP : s
end

ModP(x::ModP) = x
ModP(x::Integer) = ModP(UInt64(mod(x, Int128(MODP))), Val(:raw))
ModP(x::BigInt) = ModP(UInt64(mod(x, BigInt(MODP))), Val(:raw))
function ModP(x::Rational)
    d = ModP(denominator(x))
    iszero(d) && throw(DivideError())
    return ModP(numerator(x)) * inv(d)
end

Base.:+(a::ModP, b::ModP) = (s = a.v + b.v; ModP(s >= MODP ? s - MODP : s, Val(:raw)))
Base.:-(a::ModP, b::ModP) = ModP(a.v >= b.v ? a.v - b.v : a.v + MODP - b.v, Val(:raw))
Base.:-(a::ModP) = ModP(a.v == 0 ? UInt64(0) : MODP - a.v, Val(:raw))
Base.:*(a::ModP, b::ModP) = ModP(_redp(UInt128(a.v) * UInt128(b.v)), Val(:raw))
Base.inv(a::ModP) = (a.v == 0 && throw(DivideError()); ModP(UInt64(invmod(Int64(a.v), Int64(MODP))), Val(:raw)))
Base.:/(a::ModP, b::ModP) = a * inv(b)
Base.iszero(a::ModP) = a.v == 0
Base.isone(a::ModP) = a.v == 1
Base.zero(::Type{ModP}) = ModP(UInt64(0), Val(:raw))
Base.one(::Type{ModP}) = ModP(UInt64(1), Val(:raw))
Base.zero(::ModP) = zero(ModP)
Base.one(::ModP) = one(ModP)
Base.:(==)(a::ModP, b::ModP) = a.v == b.v
Base.hash(a::ModP, h::UInt) = hash(a.v, h)
Base.convert(::Type{ModP}, x::Union{Integer,Rational}) = ModP(x)
Base.promote_rule(::Type{ModP}, ::Type{<:Integer}) = ModP
Base.promote_rule(::Type{ModP}, ::Type{<:Rational}) = ModP
Base.show(io::IO, a::ModP) = print(io, a.v, " mod p")
function Base.:^(a::ModP, k::Integer)
    k < 0 && return inv(a)^(-k)
    r = one(ModP); b = a
    while k > 0
        isodd(k) && (r *= b)
        b *= b; k >>= 1
    end
    return r
end

"""
    rational_reconstruct(a::ModP) -> Rational{BigInt}

Smallest rational n/d with n ≡ a·d (mod p) and |n|, d ≤ √(p/2). Throws if none exists.
"""
function rational_reconstruct(a::ModP)
    p = Int128(MODP)
    bound = isqrt(p ÷ 2)
    r0, r1 = p, Int128(a.v)
    t0, t1 = Int128(0), Int128(1)
    while r1 > bound
        q = r0 ÷ r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    end
    (t1 == 0 || abs(t1) > bound) && throw(ArgumentError("rational reconstruction failed"))
    n, d = r1, t1
    if d < 0
        n, d = -n, -d
    end
    gcd(n, d) == 1 || throw(ArgumentError("rational reconstruction failed (gcd)"))
    return Rational{BigInt}(BigInt(n), BigInt(d))
end
