# Ansätze: lazy descriptions of the span a function-valued decision lives in.
# Nothing is enumerated until compile time (`ansatz_elements`).

abstract type Ansatz end

"All monomials in `vars` with total degree in `deg` (an Int means 0:deg)."
struct PolyAnsatz <: Ansatz
    vars::Vector{Int}
    degs::Vector{Int}
end
"""
    Poly(vars; deg)

Monomial ansatz in the given model variables. `deg` is an `Int` (all degrees
0:deg) or a range/collection of degrees, e.g. `Poly(x; deg = 1:2)`.
"""
function Poly(vars::AbstractVector{AuxVar}; deg)
    degs = deg isa Integer ? collect(0:deg) : sort!(unique(collect(Int, deg)))
    return PolyAnsatz(sort!(unique([v.index for v in vars])), degs)
end
Poly(v::AuxVar; deg) = Poly([v]; deg = deg)

"Span of known polynomials, e.g. `Span(E, Z, E^2)`."
struct SpanAnsatz <: Ansatz
    polys::Vector{KnownPoly}
end
"Build an ansatz from known polynomials. Supply them as separate arguments or as a vector."
Span(ps...) = SpanAnsatz(KnownPoly[KnownPoly(p) for p in ps])
Span(ps::AbstractVector) = SpanAnsatz(KnownPoly[KnownPoly(p) for p in ps])

"Bernstein basis of degree d in the model's time variable on its interval."
struct BernsteinAnsatz <: Ansatz
    t::Int
    d::Int
end
"Build the degree-`d` Bernstein basis on the interval declared by [`time!`](@ref)."
Bernstein(t::AuxVar, d::Integer) = BernsteinAnsatz(t.index, d)

"Direct sum A ⊕ B: concatenated element lists."
struct SumAnsatz <: Ansatz
    parts::Vector{Ansatz}
end
"Tensor product A ⊗ B: all products of elements."
struct TensorAnsatz <: Ansatz
    a::Ansatz
    b::Ansatz
end
"Combine two ansätze by concatenating their basis elements, `A ⊕ B`."
⊕(a::Ansatz, b::Ansatz) = SumAnsatz(Ansatz[_parts(a)..., _parts(b)...])
_parts(a::SumAnsatz) = a.parts
_parts(a::Ansatz) = (a,)
"Build a tensor-product ansatz `A ⊗ B` from all pairwise products of basis elements."
⊗(a::Ansatz, b::Ansatz) = TensorAnsatz(a, b)

ansatz_degree(a::PolyAnsatz) = maximum(a.degs; init = 0)
ansatz_degree(a::SpanAnsatz) = maximum(degree, a.polys; init = 0)
ansatz_degree(a::BernsteinAnsatz) = a.d
ansatz_degree(a::SumAnsatz) = maximum(ansatz_degree, a.parts; init = 0)
ansatz_degree(a::TensorAnsatz) = ansatz_degree(a.a) + ansatz_degree(a.b)

ansatz_length(a::PolyAnsatz) = sum(d -> binomial(length(a.vars) + d - 1, d), a.degs; init = 0)
ansatz_length(a::SpanAnsatz) = length(a.polys)
ansatz_length(a::BernsteinAnsatz) = a.d + 1
ansatz_length(a::SumAnsatz) = sum(ansatz_length, a.parts; init = 0)
ansatz_length(a::TensorAnsatz) = ansatz_length(a.a) * ansatz_length(a.b)

"""
Element table produced at compile time: `atoms` are polynomials, each element
is a product of atoms (indices). Monomial atoms are deduplicated.
"""
struct ElementTable{T,B}
    atoms::Vector{SPoly{T,B}}
    elements::Vector{Vector{Int}}
end

function _atom!(atoms, index, p)
    get!(index, p) do
        push!(atoms, p)
        length(atoms)
    end
end

function ansatz_elements(a::Ansatz, ::Type{T}, ::Type{PackedMono{B}}, interval) where {T,B}
    atoms = SPoly{T,B}[]
    index = Dict{SPoly{T,B},Int}()
    els = _elements!(atoms, index, a, T, PackedMono{B}, interval)
    return ElementTable{T,B}(atoms, els)
end

function _elements!(atoms, index, a::PolyAnsatz, ::Type{T}, M, interval) where {T}
    return [[_atom!(atoms, index, SPoly{T,_B(M)}(m, one(T)))] for m in monomials_of(M, a.vars, a.degs)]
end
_B(::Type{PackedMono{B}}) where {B} = B

function _elements!(atoms, index, a::SpanAnsatz, ::Type{T}, M, interval) where {T}
    return [[_atom!(atoms, index, convert_poly(SPoly{T,_B(M)}, p.p))] for p in a.polys]
end

function _elements!(atoms, index, a::BernsteinAnsatz, ::Type{T}, M, interval) where {T}
    interval === nothing && throw(ArgumentError("Bernstein ansatz needs a model time interval (time!)"))
    lo, hi = interval
    B = _B(M)
    t = SPoly{T,B}(mono(M, a.t), one(T))
    s = inv(convert(T, hi - lo)) * (t - SPoly{T,B}(convert(T, lo)))     # s ∈ [0,1]
    oms = SPoly{T,B}(one(T)) - s
    out = Vector{Vector{Int}}()
    for k in 0:a.d
        p = convert(T, binomial(a.d, k)) * (s^k * oms^(a.d - k))
        push!(out, [_atom!(atoms, index, p)])
    end
    return out
end

function _elements!(atoms, index, a::SumAnsatz, ::Type{T}, M, interval) where {T}
    return reduce(vcat, [_elements!(atoms, index, p, T, M, interval) for p in a.parts]; init = Vector{Int}[])
end

function _elements!(atoms, index, a::TensorAnsatz, ::Type{T}, M, interval) where {T}
    ea = _elements!(atoms, index, a.a, T, M, interval)
    eb = _elements!(atoms, index, a.b, T, M, interval)
    return [vcat(x, y) for x in ea for y in eb]
end

"Expanded polynomial of element k."
function element_poly(tab::ElementTable{T,B}, k::Int) where {T,B}
    el = tab.elements[k]
    p = tab.atoms[el[1]]
    for j in 2:length(el)
        p = p * tab.atoms[el[j]]
    end
    return p
end
