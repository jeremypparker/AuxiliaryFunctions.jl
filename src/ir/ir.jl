# The intermediate representation (toolchain_design §4, report 19 §0).
#
# Original decisions d ∈ R^N: coordinate 1 is the constant "one", the others
# are JuMP scalars and the coefficients of every (symmetrised) ansatz element.
#
# Each condition c is the exact sparse affine map
#     p_c(x) = Σ_α  x^α · (C_c[α, :] · d)           (rows = monomials α)
# with a cone: "p_c ≥ 0 on S_c" (sense :ge) or "p_c ≡ 0" (sense :eq).
#
# Passes never rewrite C. They reparametrise the decisions,
#     d = H · [1; z],          H ∈ T^{N × (1+nz)},  H[1, :] = e_1ᵀ,
# and keep the reduced maps A_c = C_c · H in sync (`reparametrize!`). Column 1
# of A_c is the constant part; columns 2.. multiply the reduced decisions z.
# Every pass logs a PassRecord; the lifting map is H itself.

struct DecisionInfo
    kind::Vector{Symbol}                          # :one, :scalar, :aux
    jumpvar::Vector{Union{Nothing,JuMP.VariableRef}}
    fun::Vector{Int}                              # aux function id, 0 otherwise
    elem::Vector{Int}                             # element index within that function
end
DecisionInfo() = DecisionInfo([:one], Union{Nothing,JuMP.VariableRef}[nothing], [0], [0])
Base.length(d::DecisionInfo) = length(d.kind)
function push_decision!(d::DecisionInfo, kind, v, f, e)
    push!(d.kind, kind); push!(d.jumpvar, v); push!(d.fun, f); push!(d.elem, e)
    return length(d.kind)
end

"""
A Gram block: the multiplier of localiser `localiser` (0 = the SOS part σ₀).

`basis` is a monomial basis m. If `U === nothing` the block is Q ⪰ 0 on m
(σ = mᵀQm). Otherwise `U` (|m| × k, complex) is a symmetry-adapted basis and
σ = mᵀ(U H U*)m with H ⪰ 0 of size k (real symmetric if `!hermitian`; for a
non-real character the block also stands for its conjugate, σ += conj, i.e.
2·Re). Set by `SymmetryBlocks`.

`ncomp > 1` (non-abelian groups): U = [U₁ … U_d] holds the d components of
each irreducible copy, and the block stands for Σᵢ Uᵢ H Uᵢ* with one shared H of
size `size(U,2) ÷ ncomp`.
"""
mutable struct GramBlock{B}
    localiser::Int
    basis::Vector{PackedMono{B}}
    U::Union{Nothing,SparseMatrixCSC{ComplexF64,Int}}
    hermitian::Bool
    ncomp::Int        # number of irrep components sharing one H (SymmetryBlocks, non-abelian); 1 otherwise
    F::Any            # nothing, or an exact face basis (k × |basis| SparseMatrixCSC{T}): Gram basis F·m (ForcedZeros)
end
GramBlock{B}(localiser::Int, basis::Vector{PackedMono{B}}) where {B} = GramBlock{B}(localiser, basis, nothing, false, 1, nothing)
GramBlock{B}(localiser::Int, basis::Vector{PackedMono{B}}, U, hermitian::Bool) where {B} =
    GramBlock{B}(localiser, basis, U, hermitian, 1, nothing)
GramBlock{B}(localiser::Int, basis::Vector{PackedMono{B}}, U, hermitian::Bool, ncomp::Integer) where {B} =
    GramBlock{B}(localiser, basis, U, hermitian, Int(ncomp), nothing)
function blocksize(b::GramBlock)
    b.F !== nothing && return size(b.F, 1)
    return b.U === nothing ? length(b.basis) : size(b.U, 2) ÷ b.ncomp
end

"""
Sparse coefficient maps for one polynomial condition. The rows of `C` and
`A` are indexed by `monos`. `C` acts on the original decisions and `A`
on the reduced decisions, with any row scaling included in `A`.
`blocks` and `eqmults` specify bases for SOS and free multipliers.
"""
mutable struct ConditionIR{T,B}
    name::String
    sense::Symbol                                 # :ge or :eq
    monos::Vector{PackedMono{B}}                  # row monomials (rows of C and A)
    C::SparseMatrixCSC{T,Int}                     # original decisions
    A::SparseMatrixCSC{T,Int}                     # reduced decisions (C * H)
    localisers::Vector{SPoly{T,B}}                # g_j ≥ 0  (Putinar multipliers)
    equalities::Vector{SPoly{T,B}}                # h_k = 0  (free multipliers)
    degree::Int                                   # certificate degree D (0 = automatic)
    blocks::Vector{GramBlock{B}}                  # set by basis passes
    eqmults::Vector{Vector{PackedMono{B}}}        # monomial basis of each free multiplier
    info::Dict{Symbol,Any}
end

"Per aux function: its element table (after symmetrisation) and decision coordinates."
struct FunctionIR{T,B}
    name::Symbol
    table::ElementTable{T,B}
    coords::UnitRange{Int}
end

struct PassRecord
    pass::String
    seconds::Float64
    summary::String
    data::Dict{Symbol,Any}
end

"""
Intermediate representation shared by compiler passes. `conditions` stores
the sparse maps and certificate data. The lift `H` maps a reduced decision
vector with a leading 1 back to the original decisions.
"""
mutable struct ProblemIR{T,B}
    nvars::Int
    nstates::Int
    tvar::Int
    varnames::Vector{String}
    dec::DecisionInfo
    H::SparseMatrixCSC{T,Int}
    conditions::Vector{ConditionIR{T,B}}
    functions::Vector{FunctionIR{T,B}}
    symmetries::Vector{SymmetryGenerator}
    log::Vector{PassRecord}
    options::Dict{Symbol,Any}
end

coefftype(::ProblemIR{T}) where {T} = T
monotype(::ProblemIR{T,B}) where {T,B} = PackedMono{B}
nreduced(ir::ProblemIR) = size(ir.H, 2) - 1

"""
    reparametrize!(ir, K)

Compose the decision map with K ∈ T^{(1+nz) × (1+nz′)}, where K[1,:] = e_1ᵀ
(the constant stays the constant): H ← H·K and A_c ← A_c·K for every condition.
"""
function reparametrize!(ir::ProblemIR{T}, K::SparseMatrixCSC{T,Int}) where {T}
    size(K, 1) == size(ir.H, 2) || throw(DimensionMismatch("reparametrize!: K has $(size(K,1)) rows, expected $(size(ir.H,2))"))
    ir.H = dropzeros!(ir.H * K)
    for c in ir.conditions
        c.A = dropzeros!(c.A * K)
        haskey(c.info, :param_A) && (c.info[:param_A] = dropzeros!(c.info[:param_A] * K))
    end
    return ir
end

"E₁'s reduced columns of a parametric condition (E₀ + θ·E₁), or `nothing`."
param_matrix(c::ConditionIR) = get(c.info, :param_A, nothing)

"Rows of A that are not identically zero (the generic support), as row indices. For a parametric
condition this is the support for generic θ (rows of A or of the parametric part)."
function support_rows(c::ConditionIR)
    nz = falses(size(c.A, 1))
    for At in (c.A, param_matrix(c))
        At === nothing && continue
        rv = rowvals(At)
        for j in 1:size(At, 2), k in nzrange(At, j)
            nz[rv[k]] = true
        end
    end
    return findall(nz)
end

support(c::ConditionIR) = c.monos[support_rows(c)]

"Variables used by the condition (support and localisers)."
function condition_vars(c::ConditionIR)
    s = Set{Int}()
    for m in support(c)
        union!(s, indices(m))
    end
    for g in c.localisers, (m, _) in g
        union!(s, indices(m))
    end
    for h in c.equalities, (m, _) in h
        union!(s, indices(m))
    end
    # rows on orbit representatives: the support is the orbit closure
    get(c.info, :orbit_rows, false) === true && return close_vars(c.info[:orbit_group], s)
    return sort!(collect(s))
end

function log!(ir::ProblemIR, pass, seconds, summary; data...)
    push!(ir.log, PassRecord(String(pass), seconds, summary, Dict{Symbol,Any}(data)))
    return nothing
end

function Base.show(io::IO, ir::ProblemIR{T,B}) where {T,B}
    println(io, "ProblemIR{$T, PackedMono{$B}}: $(ir.nvars) variables, $(length(ir.dec)) decisions → $(nreduced(ir)) reduced")
    for c in ir.conditions
        bs = [blocksize(b) for b in c.blocks]
        println(io, "  ", c.name, " (", c.sense, "): ", length(support_rows(c)), " support rows, ",
            length(c.localisers), " localisers, Gram blocks ", isempty(bs) ? "-" : summarize_blocks(bs))
    end
    for r in ir.log
        println(io, "  pass ", r.pass, " (", round(r.seconds; digits = 3), " s): ", r.summary)
    end
end

function summarize_blocks(bs)
    isempty(bs) && return "none"
    c = Dict{Int,Int}()
    for b in bs
        c[b] = get(c, b, 0) + 1
    end
    return join(["$(v)×$(k)" for (k, v) in sort!(collect(c); rev = true)], ", ")
end
