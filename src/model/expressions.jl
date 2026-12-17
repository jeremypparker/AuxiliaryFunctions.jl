# Operator-level expressions. Nothing is expanded at modelling time: an
# expression is a linear combination of
#   - a known polynomial,
#   - JuMP scalar affine expressions times known polynomials,
#   - known polynomials times *nodes*: a function-valued decision, or an
#     operator applied to a sub-expression.

mutable struct AuxFunction
    name::Symbol
    ansatz::Ansatz
    id::Int
    problem::Any                      # AuxProblem (untyped to avoid a cycle)
end
Base.show(io::IO, f::AuxFunction) = print(io, "AuxFunction ", f.name)

abstract type AuxExpr end
abstract type AuxNode end

struct FunNode <: AuxNode
    f::AuxFunction
end
struct OpNode <: AuxNode
    op::AuxOperator
    arg::AuxExpr
end

const JuMPAff = JuMP.GenericAffExpr{Float64,JuMP.VariableRef}

"Linear combination: const + Σ aff_i·p_i + Σ q_j·node_j."
struct AuxAffine <: AuxExpr
    constant::KP
    scalars::Vector{Tuple{JuMPAff,KP}}
    nodes::Vector{Tuple{KP,AuxNode}}
end
AuxAffine() = AuxAffine(KP(), Tuple{JuMPAff,KP}[], Tuple{KP,AuxNode}[])

"Handle to a function-valued decision; behaves as an expression."
struct AuxFunctionRef <: AuxExpr
    f::AuxFunction
end
Base.show(io::IO, r::AuxFunctionRef) = print(io, r.f.name)

# ---------------------------------------------------------------- conversion
affine(e::AuxAffine) = e
affine(r::AuxFunctionRef) = AuxAffine(KP(), Tuple{JuMPAff,KP}[], Tuple{KP,AuxNode}[(KP(one(QQ)), FunNode(r.f))])
affine(p::PolyLike) = AuxAffine(KnownPoly(p).p, Tuple{JuMPAff,KP}[], Tuple{KP,AuxNode}[])
affine(c::Number) = affine(KnownPoly(c))
affine(v::JuMP.AbstractJuMPScalar) = AuxAffine(KP(), Tuple{JuMPAff,KP}[(convert(JuMPAff, v), KP(one(QQ)))], Tuple{KP,AuxNode}[])
affine(v::JuMP.AbstractJuMPScalar, p::PolyLike) = AuxAffine(KP(), Tuple{JuMPAff,KP}[(convert(JuMPAff, v), KnownPoly(p).p)], Tuple{KP,AuxNode}[])

function _add(a::AuxAffine, b::AuxAffine, s::Int = 1)
    c = s == 1 ? a.constant + b.constant : a.constant - b.constant
    sc = copy(a.scalars)
    for (aff, p) in b.scalars
        push!(sc, (aff, s == 1 ? p : -p))
    end
    nd = copy(a.nodes)
    for (q, n) in b.nodes
        push!(nd, (s == 1 ? q : -q, n))
    end
    return AuxAffine(c, sc, nd)
end
function _scale(a::AuxAffine, q::KP)
    return AuxAffine(a.constant * q, [(aff, p * q) for (aff, p) in a.scalars], [(r * q, n) for (r, n) in a.nodes])
end

const AuxOperand = Union{AuxExpr,PolyLike,Number,JuMP.AbstractJuMPScalar}

Base.:+(a::AuxExpr, b::AuxExpr) = _add(affine(a), affine(b))
Base.:-(a::AuxExpr, b::AuxExpr) = _add(affine(a), affine(b), -1)
Base.:-(a::AuxExpr) = _scale(affine(a), KP(-one(QQ)))
Base.:+(a::AuxExpr) = affine(a)
for S in (PolyLike, Number, JuMP.AbstractJuMPScalar)
    @eval begin
        Base.:+(a::AuxExpr, b::$S) = _add(affine(a), affine(b))
        Base.:+(a::$S, b::AuxExpr) = _add(affine(a), affine(b))
        Base.:-(a::AuxExpr, b::$S) = _add(affine(a), affine(b), -1)
        Base.:-(a::$S, b::AuxExpr) = _add(affine(a), affine(b), -1)
    end
end
Base.:*(q::PolyLike, a::AuxExpr) = _scale(affine(a), KnownPoly(q).p)
Base.:*(a::AuxExpr, q::PolyLike) = q * a
Base.:*(c::Number, a::AuxExpr) = _scale(affine(a), KP(exact(c)))
Base.:*(a::AuxExpr, c::Number) = c * a
Base.:/(a::AuxExpr, c::Number) = _scale(affine(a), KP(inv(exact(c))))

# JuMP scalars mixed with known polynomials give AuxAffine.
Base.:+(a::JuMP.AbstractJuMPScalar, b::PolyLike) = _add(affine(a), affine(b))
Base.:+(a::PolyLike, b::JuMP.AbstractJuMPScalar) = _add(affine(a), affine(b))
Base.:-(a::JuMP.AbstractJuMPScalar, b::PolyLike) = _add(affine(a), affine(b), -1)
Base.:-(a::PolyLike, b::JuMP.AbstractJuMPScalar) = _add(affine(a), affine(b), -1)
Base.:*(a::JuMP.AbstractJuMPScalar, b::PolyLike) = affine(a, b)
Base.:*(a::PolyLike, b::JuMP.AbstractJuMPScalar) = affine(b, a)

# JuMP's macros route arithmetic through MutableArithmetics; tell it the result type.
const _MA = JuMP._MA
for op in (:+, :-, :*)
    @eval begin
        _MA.promote_operation(::typeof($op), ::Type{<:AuxExpr}, ::Type{<:AuxExpr}) = AuxAffine
        _MA.promote_operation(::typeof($op), ::Type{<:AuxExpr}, ::Type{<:AuxOperand}) = AuxAffine
        _MA.promote_operation(::typeof($op), ::Type{<:AuxOperand}, ::Type{<:AuxExpr}) = AuxAffine
    end
end
Base.zero(::Type{<:AuxExpr}) = AuxAffine()
Base.zero(::AuxExpr) = AuxAffine()

# ---------------------------------------------------------------- operators
_opnode(op, e) = AuxAffine(KP(), Tuple{JuMPAff,KP}[], Tuple{KP,AuxNode}[(KP(one(QQ)), OpNode(op, affine(e)))])

"Lie derivative along the model's state dynamics."
Lie(e::Union{AuxExpr,PolyLike}) = _opnode(LieOp(), e)
"Partial time derivative."
∂t(e::Union{AuxExpr,PolyLike}) = _opnode(DtOp(), e)
"Substitute a value for a variable: `at(V, t => 0)`."
at(e::Union{AuxExpr,PolyLike}, sub::Pair{AuxVar,<:Number}) = _opnode(AtOp(sub.first.index, exact(sub.second)), e)
(r::AuxFunctionRef)(sub::Pair{AuxVar,<:Number}) = at(r, sub)

# ---------------------------------------------------------------- conditions
"`expr ≥ 0` (sense :ge) or `expr == 0` (sense :eq), not yet attached to a set."
struct ConditionSpec
    expr::AuxAffine
    sense::Symbol
end
Base.:(>=)(a::AuxExpr, b::AuxOperand) = ConditionSpec(affine(a - b), :ge)
Base.:(>=)(a::AuxOperand, b::AuxExpr) = ConditionSpec(affine(a - b), :ge)
Base.:(>=)(a::AuxExpr, b::AuxExpr) = ConditionSpec(affine(a - b), :ge)
Base.:(<=)(a::AuxExpr, b::AuxOperand) = ConditionSpec(affine(b - a), :ge)
Base.:(<=)(a::AuxOperand, b::AuxExpr) = ConditionSpec(affine(b - a), :ge)
Base.:(<=)(a::AuxExpr, b::AuxExpr) = ConditionSpec(affine(b - a), :ge)
Base.:(==)(a::AuxExpr, b::AuxOperand) = ConditionSpec(affine(a - b), :eq)
Base.:(==)(a::AuxOperand, b::AuxExpr) = ConditionSpec(affine(a - b), :eq)
Base.:(==)(a::AuxExpr, b::AuxExpr) = ConditionSpec(affine(a - b), :eq)

# ---------------------------------------------------------------- degree estimate
function expr_degree(e::AuxAffine, dyndeg::Int)
    d = degree(e.constant)
    for (_, p) in e.scalars
        d = max(d, degree(p))
    end
    for (q, n) in e.nodes
        d = max(d, degree(q) + node_degree(n, dyndeg))
    end
    return d
end
node_degree(n::FunNode, dyndeg) = ansatz_degree(n.f.ansatz)
node_degree(n::OpNode, dyndeg) = max(expr_degree(n.arg, dyndeg) + max(degree_shift(n.op, dyndeg), 0), 0)
expr_degree(r::AuxFunctionRef, dyndeg) = ansatz_degree(r.f.ansatz)
