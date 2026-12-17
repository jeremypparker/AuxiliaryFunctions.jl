# Packed monomials (report 18 §1.1).
#
# A monomial is a sorted multiset of variable indices packed into a UInt128,
# with B bits per slot and slot value 0 meaning "empty". Slot 1 (lowest bits)
# holds the smallest index. Degree ≤ 128/B, variable index ≤ 2^B - 1.
#
#   B = 16 : degree ≤ 8,  n ≤ 65535   (large Galerkin systems)
#   B = 8  : degree ≤ 16, n ≤ 255     (moderate n, moderate degree)
#   B = 4  : degree ≤ 32, n ≤ 15      (small n, high degree)

struct PackedMono{B}
    bits::UInt128
end

const MAXSLOTS = 32

maxdegree(::Type{PackedMono{B}}) where {B} = 128 ÷ B
maxvar(::Type{PackedMono{B}}) where {B} = (1 << B) - 1
@inline slotmask(::Type{PackedMono{B}}) where {B} = (UInt128(1) << B) - UInt128(1)

Base.isless(a::PackedMono{B}, b::PackedMono{B}) where {B} = isless(a.bits, b.bits)
Base.hash(a::PackedMono, h::UInt) = hash(a.bits, h)
Base.:(==)(a::PackedMono{B}, b::PackedMono{B}) where {B} = a.bits == b.bits
Base.one(::Type{PackedMono{B}}) where {B} = PackedMono{B}(UInt128(0))
isconstant(m::PackedMono) = m.bits == 0

@inline function degree(m::PackedMono{B}) where {B}
    m.bits == 0 && return 0
    return cld(128 - leading_zeros(m.bits), B)
end

"Unpack into `buf` (ascending indices); return the degree."
@inline function unpack!(buf::AbstractVector{<:Integer}, m::PackedMono{B}) where {B}
    d = 0
    x = m.bits
    mask = slotmask(PackedMono{B})
    while x != 0
        d += 1
        @inbounds buf[d] = (x & mask) % UInt16
        x >>= B
    end
    return d
end

"Pack the first `d` (ascending) entries of `buf`."
@inline function pack(::Type{PackedMono{B}}, buf::AbstractVector{<:Integer}, d::Int) where {B}
    x = UInt128(0)
    @inbounds for s in d:-1:1
        x = (x << B) | UInt128(buf[s])
    end
    return PackedMono{B}(x)
end

function mono(::Type{PackedMono{B}}, idx::Integer...) where {B}
    length(idx) <= maxdegree(PackedMono{B}) ||
        throw(ArgumentError("degree $(length(idx)) exceeds capacity $(maxdegree(PackedMono{B})) of PackedMono{$B}"))
    for i in idx
        1 <= i <= maxvar(PackedMono{B}) ||
            throw(ArgumentError("variable index $i outside 1:$(maxvar(PackedMono{B})) for PackedMono{$B}"))
    end
    v = sort!(UInt16[i for i in idx])
    return pack(PackedMono{B}, v, length(v))
end
mono(::Type{PackedMono{B}}, idx::AbstractVector{<:Integer}) where {B} = mono(PackedMono{B}, idx...)

function indices(m::PackedMono)
    buf = zeros(UInt16, MAXSLOTS)
    d = unpack!(buf, m)
    return Int[buf[i] for i in 1:d]
end

"(variable, exponent) pairs in increasing variable order."
function exponents(m::PackedMono)
    out = Tuple{Int,Int}[]
    for i in indices(m)
        if !isempty(out) && out[end][1] == i
            out[end] = (i, out[end][2] + 1)
        else
            push!(out, (i, 1))
        end
    end
    return out
end

"Repack a monomial into another slot width."
function repack(::Type{PackedMono{C}}, m::PackedMono{B}) where {B,C}
    B == C && return PackedMono{C}(m.bits)
    buf = zeros(UInt16, MAXSLOTS)
    d = unpack!(buf, m)
    d <= maxdegree(PackedMono{C}) || throw(ArgumentError("degree $d exceeds capacity of PackedMono{$C}"))
    d > 0 && buf[d] > maxvar(PackedMono{C}) && throw(ArgumentError("variable index too large for PackedMono{$C}"))
    return pack(PackedMono{C}, buf, d)
end

# ----------------------------------------------------------------- products
@inline function _checkdeg(::Type{PackedMono{B}}, d) where {B}
    d <= maxdegree(PackedMono{B}) ||
        throw(DegreeOverflow(d, maxdegree(PackedMono{B})))
end

struct DegreeOverflow <: Exception
    d::Int
    cap::Int
end
Base.showerror(io::IO, e::DegreeOverflow) =
    print(io, "monomial degree $(e.d) exceeds packed capacity $(e.cap)")

"Monomial workspace: four slot buffers, reused to avoid allocation."
struct MonoWork
    b1::Vector{UInt16}
    b2::Vector{UInt16}
    b3::Vector{UInt16}
    b4::Vector{UInt16}
end
MonoWork() = MonoWork((zeros(UInt16, 2MAXSLOTS + 2) for _ in 1:4)...)

function monomul(a::PackedMono{B}, b::PackedMono{B}, w::MonoWork = MonoWork()) where {B}
    a.bits == 0 && return b
    b.bits == 0 && return a
    da = unpack!(w.b1, a); db = unpack!(w.b2, b)
    _checkdeg(PackedMono{B}, da + db)
    i = 1; j = 1; k = 0
    out = w.b3
    @inbounds while i <= da || j <= db
        k += 1
        if j > db || (i <= da && w.b1[i] <= w.b2[j])
            out[k] = w.b1[i]; i += 1
        else
            out[k] = w.b2[j]; j += 1
        end
    end
    return pack(PackedMono{B}, out, k)
end

"Insert variable `v` into the ascending buffer `buf[1:d]`, writing to `out`; return new length."
@inline function insert_sorted!(out, buf, d::Int, v::UInt16)
    k = 1; s = 1; ins = false
    @inbounds while s <= d
        if !ins && v <= buf[s]
            out[k] = v; k += 1; ins = true
        end
        out[k] = buf[s]; k += 1; s += 1
    end
    if !ins
        @inbounds out[k] = v; k += 1
    end
    return k - 1
end

function mulvar(m::PackedMono{B}, v::Integer, w::MonoWork = MonoWork()) where {B}
    d = unpack!(w.b1, m)
    _checkdeg(PackedMono{B}, d + 1)
    k = insert_sorted!(w.b2, w.b1, d, UInt16(v))
    return pack(PackedMono{B}, w.b2, k)
end

"Does `a` divide `b` (multiset inclusion)?"
function divides(a::PackedMono{B}, b::PackedMono{B}) where {B}
    ia = indices(a); ib = indices(b)
    i = 1; j = 1
    while i <= length(ia)
        while j <= length(ib) && ib[j] < ia[i]
            j += 1
        end
        (j > length(ib) || ib[j] != ia[i]) && return false
        i += 1; j += 1
    end
    return true
end

"b / a, assuming a divides b."
function quotient(b::PackedMono{B}, a::PackedMono{B}) where {B}
    ia = indices(a); ib = indices(b)
    out = UInt16[]
    i = 1
    for v in ib
        if i <= length(ia) && ia[i] == v
            i += 1
        else
            push!(out, v)
        end
    end
    i == length(ia) + 1 || throw(ArgumentError("quotient: monomial does not divide"))
    return pack(PackedMono{B}, out, length(out))
end

"All distinct sub-multisets (divisors) of `m`, including 1 and `m`."
function submonos(m::PackedMono{B}) where {B}
    ex = exponents(m)
    out = PackedMono{B}[]
    buf = UInt16[]
    function rec(k)
        if k > length(ex)
            push!(out, pack(PackedMono{B}, buf, length(buf)))
            return
        end
        v, e = ex[k]
        for c in 0:e
            for _ in 1:c
                push!(buf, v)
            end
            rec(k + 1)
            for _ in 1:c
                pop!(buf)
            end
        end
    end
    rec(1)
    return out
end

"Variable indices with odd exponent (the parity vector of the exponent)."
function oddvars(m::PackedMono)
    return [v for (v, e) in exponents(m) if isodd(e)]
end

"Monomial with all exponents doubled."
function mono_square(m::PackedMono{B}, w::MonoWork = MonoWork()) where {B}
    return monomul(m, m, w)
end

"Enumerate all monomials of degree in `degs` over the variables `vars` (sorted ascending)."
function monomials_of(::Type{PackedMono{B}}, vars::AbstractVector{<:Integer}, degs) where {B}
    vs = sort!(unique(collect(Int, vars)))
    out = PackedMono{B}[]
    buf = UInt16[]
    function rec(start, left)
        if left == 0
            push!(out, pack(PackedMono{B}, buf, length(buf)))
            return
        end
        for k in start:length(vs)
            push!(buf, UInt16(vs[k]))
            rec(k, left - 1)
            pop!(buf)
        end
    end
    for d in degs
        d < 0 && continue
        _checkdeg(PackedMono{B}, d)
        rec(1, d)
    end
    return out
end

function Base.show(io::IO, m::PackedMono)
    ex = exponents(m)
    if isempty(ex)
        print(io, "1")
        return
    end
    print(io, join([e == 1 ? "x$v" : "x$v^$e" for (v, e) in ex], "*"))
end
