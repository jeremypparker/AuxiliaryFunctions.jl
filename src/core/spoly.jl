# Sparse polynomials over a generic coefficient ring T, keyed by packed monomials.
# T is Rational{Int} / Rational{BigInt} (structure + exact values), ModP (rank,
# kernels) or Float64 (solver values, rounded once from exact data).

struct SPoly{T,B}
    terms::Dict{PackedMono{B},T}
end
SPoly{T,B}() where {T,B} = SPoly{T,B}(Dict{PackedMono{B},T}())
SPoly{T,B}(m::PackedMono{B}, c) where {T,B} =
    iszero(c) ? SPoly{T,B}() : SPoly{T,B}(Dict(m => convert(T, c)))
SPoly{T,B}(c::Number) where {T,B} = SPoly{T,B}(one(PackedMono{B}), c)

Base.length(p::SPoly) = length(p.terms)
Base.isempty(p::SPoly) = isempty(p.terms)
Base.iszero(p::SPoly) = isempty(p.terms)
Base.iterate(p::SPoly, s...) = iterate(p.terms, s...)
Base.getindex(p::SPoly{T}, m::PackedMono) where {T} = get(p.terms, m, zero(T))
Base.copy(p::SPoly{T,B}) where {T,B} = SPoly{T,B}(copy(p.terms))
Base.eltype(::Type{SPoly{T,B}}) where {T,B} = Pair{PackedMono{B},T}
monos(p::SPoly) = keys(p.terms)
coefftype(::SPoly{T}) where {T} = T
Base.zero(::Type{SPoly{T,B}}) where {T,B} = SPoly{T,B}()
Base.:(==)(p::SPoly, q::SPoly) = p.terms == q.terms
Base.hash(p::SPoly, h::UInt) = hash(p.terms, hash(:SPoly, h))

"acc[m] += c, dropping the entry if it cancels exactly."
@inline function addto!(acc::Dict{PackedMono{B},T}, m::PackedMono{B}, c::T) where {T,B}
    iszero(c) && return acc
    v = get(acc, m, zero(T)) + c
    if iszero(v)
        delete!(acc, m)
    else
        acc[m] = v
    end
    return acc
end
addto!(p::SPoly{T,B}, m::PackedMono{B}, c::T) where {T,B} = (addto!(p.terms, m, c); p)

function add!(p::SPoly{T,B}, q::SPoly{T,B}, s = one(T)) where {T,B}
    for (m, c) in q.terms
        addto!(p.terms, m, s * c)
    end
    return p
end

Base.:+(p::SPoly{T,B}, q::SPoly{T,B}) where {T,B} = add!(copy(p), q)
Base.:-(p::SPoly{T,B}, q::SPoly{T,B}) where {T,B} = add!(copy(p), q, -one(T))
Base.:-(p::SPoly{T,B}) where {T,B} = SPoly{T,B}(Dict(m => -c for (m, c) in p.terms))
function Base.:*(a::Number, p::SPoly{T,B}) where {T,B}
    s = convert(T, a)
    iszero(s) && return SPoly{T,B}()
    return SPoly{T,B}(Dict(m => s * c for (m, c) in p.terms))
end
Base.:*(p::SPoly, a::Number) = a * p

function mul!(acc::SPoly{T,B}, p::SPoly{T,B}, q::SPoly{T,B}, s::T = one(T), w::MonoWork = MonoWork()) where {T,B}
    for (mp, cp) in p.terms
        cps = s * cp
        for (mq, cq) in q.terms
            addto!(acc.terms, monomul(mp, mq, w), cps * cq)
        end
    end
    return acc
end
Base.:*(p::SPoly{T,B}, q::SPoly{T,B}) where {T,B} = mul!(SPoly{T,B}(), p, q)

function Base.:^(p::SPoly{T,B}, k::Integer) where {T,B}
    k < 0 && throw(DomainError(k))
    r = SPoly{T,B}(one(T))
    for _ in 1:k
        r = r * p
    end
    return r
end

degree(p::SPoly) = isempty(p.terms) ? -1 : maximum(degree, keys(p.terms))
mindegree(p::SPoly) = isempty(p.terms) ? -1 : minimum(degree, keys(p.terms))

"Variables appearing in `p`."
function variables(p::SPoly)
    s = Set{Int}()
    for m in keys(p.terms)
        union!(s, indices(m))
    end
    return sort!(collect(s))
end

"Convert coefficients (and optionally slot width)."
function convert_poly(::Type{SPoly{S,C}}, p::SPoly{T,B}) where {S,C,T,B}
    out = SPoly{S,C}()
    sizehint!(out.terms, length(p))
    for (m, c) in p.terms
        mm = C == B ? PackedMono{C}(m.bits) : repack(PackedMono{C}, m)
        addto!(out.terms, mm, convert_coeff(S, c))
    end
    return out
end

convert_coeff(::Type{S}, c) where {S} = convert(S, c)
convert_coeff(::Type{Float64}, c::Rational) = Float64(c)
convert_coeff(::Type{ModP}, c) = ModP(c)
convert_coeff(::Type{Rational{Int}}, c::Rational{BigInt}) = Rational{Int}(c)   # throws InexactError on overflow

"Evaluate at a point `x` (indexed by variable index)."
function evaluate(p::SPoly{T}, x::AbstractVector) where {T}
    S = promote_type(eltype(x), T === ModP ? Int : T)
    acc = zero(S)
    for (m, c) in p.terms
        t = convert(S, c)
        for (v, e) in exponents(m)
            t *= convert(S, x[v])^e
        end
        acc += t
    end
    return acc
end

"Sorted (by packed bits) list of terms; deterministic iteration order."
sortedterms(p::SPoly) = sort!(collect(p.terms); by = first)

function Base.show(io::IO, p::SPoly)
    if isempty(p.terms)
        print(io, "0")
        return
    end
    ts = sortedterms(p)
    print(io, join(["($(c))*$(m)" for (m, c) in ts], " + "))
end
