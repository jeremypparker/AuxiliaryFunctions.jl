# The operator-level problem stored in `model.ext[:aux]`, and the user API.

struct AuxCondition
    spec::ConditionSpec
    set::AuxSet
    degree::Union{Nothing,Int}       # certificate degree D (nothing = automatic)
    name::String
end

mutable struct AuxProblem
    vars::Vector{AuxVar}
    nstates::Int
    dynamics::Union{Nothing,AbstractDynamics}
    tvar::Int                        # 0 if no time variable
    interval::Union{Nothing,Tuple{QQ,QQ}}
    functions::Vector{AuxFunction}
    conditions::Vector{AuxCondition}
    symmetries::Vector{SignedPerm}
    passes::Any                      # nothing = default_passes()
    options::Dict{Symbol,Any}
    compiled::Any                    # CompiledProblem after compile!
end
AuxProblem() = AuxProblem(AuxVar[], 0, nothing, 0, nothing, AuxFunction[], AuxCondition[],
    SignedPerm[], nothing, Dict{Symbol,Any}(), nothing)

function add_variables!(p::AuxProblem, n::Integer, name::Symbol)
    start = length(p.vars)
    vs = [AuxVar(start + i, "$name[$i]") for i in 1:n]
    append!(p.vars, vs)
    return vs
end

aux(m::JuMP.AbstractModel) = m.ext[:aux]::AuxProblem
aux(p::AuxProblem) = p

_check_open(p::AuxProblem) = p.compiled === nothing ||
    throw(ArgumentError("model already compiled; build a new AuxModel to change it"))

"""
    state!(m, dynamics; name = :x) -> Vector{AuxVar}

Declare the state variables with their dynamics (`QuadraticDynamics` or
`PolyDynamics`). Must be called once, before `time!`.
"""
function state!(m, dyn::AbstractDynamics; name::Symbol = :x)
    p = aux(m)
    _check_open(p)
    p.dynamics === nothing || throw(ArgumentError("state! may only be called once"))
    isempty(p.vars) || throw(ArgumentError("state! must be called before any other variables"))
    p.dynamics = dyn
    p.nstates = nstates(dyn)
    return add_variables!(p, p.nstates, name)
end

"""
    time!(m, T; name = :t)  /  time!(m, (t0, t1))

Declare the time variable on [0, T] (or [t0, t1]); returns its `AuxVar`.
"""
function time!(m, T; name::Symbol = :t)
    p = aux(m)
    _check_open(p)
    p.tvar == 0 || throw(ArgumentError("time! may only be called once"))
    p.dynamics === nothing && throw(ArgumentError("call state! before time!"))
    lo, hi = T isa Tuple ? (exact(T[1]), exact(T[2])) : (zero(QQ), exact(T))
    v = add_variables!(p, 1, name)[1]
    p.vars[end] = AuxVar(v.index, string(name))
    p.tvar = v.index
    p.interval = (lo, hi)
    return p.vars[end]
end

"""
    auxfunction!(m, name, ansatz) -> AuxFunctionRef

Declare a function-valued decision variable with the given ansatz. No JuMP
variables are created until compile time.
"""
function auxfunction!(m, name::Symbol, ansatz::Ansatz)
    p = aux(m)
    _check_open(p)
    f = AuxFunction(name, ansatz, length(p.functions) + 1, p)
    push!(p.functions, f)
    return AuxFunctionRef(f)
end

"""
    condition!(m, expr ≥ 0; on = FreeSet(), degree = nothing, name = "")

Add the condition "expr ≥ 0 on S" (or "expr == 0"). `expr` must be affine in
the decisions. `degree` sets the total degree D of the Putinar certificate
(default: the expression degree rounded up to even).
"""
function condition!(m, c::ConditionSpec; on::AuxSet = FreeSet(), degree::Union{Nothing,Int} = nothing, name::AbstractString = "")
    p = aux(m)
    _check_open(p)
    nm = isempty(name) ? "c$(length(p.conditions) + 1)" : String(name)
    push!(p.conditions, AuxCondition(c, on, degree, nm))
    return AuxConditionRef(m, length(p.conditions))
end
condition!(m, b::Bool; kw...) = throw(ArgumentError("condition evaluated to a Bool; the expression contains no decision"))

struct AuxConditionRef
    model::Any
    index::Int
end

"""
    symmetry!(m, g)

Declare a symmetry of the problem: a `SignedPerm`, or a vector of signs for the
state variables (diagonal sign change). The compiler Reynolds-averages the
function-valued decisions over the generated group and checks exactly that the
reduced problem is invariant (an error is thrown otherwise).
"""
function symmetry!(m, g::SignedPerm)
    p = aux(m)
    _check_open(p)
    push!(p.symmetries, g)
    return g
end
symmetry!(m, s::AbstractVector{<:Integer}) = symmetry!(m, SignSymmetry(s))

"Replace the compiler pass pipeline (see `default_passes()`)."
set_passes!(m, passes) = (aux(m).passes = passes; nothing)
