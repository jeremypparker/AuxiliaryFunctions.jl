"""
    AuxiliaryFunctions

Auxiliary-function methods for polynomial ODEs: conditions written with
operators (`Lie`, `∂t`, `at`) on function-valued decisions over sets, compiled
to a reduced conic program (exact structure, plain MOI output).

See `DEVELOPMENT.md` and `src/passes/README.md`.
"""
module AuxiliaryFunctions

using LinearAlgebra
using SparseArrays
using Printf
import JuMP
import MathOptInterface as MOI

include("core/modp.jl")
include("core/monomial.jl")
include("core/spoly.jl")
include("core/known.jl")
include("core/dynamics.jl")
include("core/operators.jl")
include("core/symmetry.jl")

include("model/ansatz.jl")
include("model/expressions.jl")
include("model/sets.jl")
include("model/problem.jl")
include("fibres.jl")

include("ir/ir.jl")
include("ir/build.jl")
include("ir/linalg.jl")

include("passes/passes.jl")
include("passes/gram_basis.jl")
include("passes/cancellation.jl")
include("passes/symmetry.jl")
include("passes/scaling.jl")
include("passes/symmetry_blocks.jl")
include("passes/homogenise.jl")
include("passes/ideals.jl")
include("passes/free_homogeneous.jl")

include("lower.jl")
include("compile.jl")
include("shifted.jl")
include("trace_threshold.jl")
include("macros.jl")

# modelling API
export AuxModel, state!, time!, auxfunction!, condition!, symmetry!, set_passes!
export QuadraticDynamics, PolyDynamics, SignedPerm, SignSymmetry
export Poly, Span, Bernstein, ⊕, ⊗
export Lie, ∂t, at
export FreeSet, BasicSet, Ball, Interval
export compile!, compile_ir, compiled, stats, report, gram_values, coefficients, polynomial
export @state, @timevar, @auxfunction, @condition
# compiler / pass API
export ProblemIR, ConditionIR, GramBlock, AbstractPass, run_pass!, default_passes, reparametrize!,
    CheckSymmetry, Cancellation, GramBasis, SymmetryBlocks, SignBlocks, Scaling
# fibres, homogenisation, ideals
export fibre!, @fibre, Tangent, Compound, ProjectiveSphere, fibre_domain, growth, q,
    Homogeneous, Even, Forced, forcing_circle, Homogenise, IdealReduce
# shifted spectrum, invariant sub-bundles, a posteriori checks (shifted.jl)
export FreeHomogeneous, Subbundle, subbundle_basis, conserved_two_forms, primitive_subbundle, shifted_spectrum_bound,
    shifted_feasibility, shifted_workspace, shifted_feasibility!, certificate_check, trace_threshold_bound

end
