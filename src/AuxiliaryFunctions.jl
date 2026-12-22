"""
    AuxiliaryFunctions

JuMP extension for auxiliary-function bounds for polynomial ODEs.
Write conditions over semialgebraic sets using operators such as
[`Lie`](@ref) and [`∂t`](@ref), then solve the compiled conic program.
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
include("core/group.jl")          # uses GF2Span (passes/symmetry.jl) at run time only
include("core/linear_action.jl")

include("model/ansatz.jl")
include("model/expressions.jl")
include("model/sets.jl")
include("model/problem.jl")
include("fibres.jl")

include("ir/ir.jl")
include("ir/build.jl")
include("ir/linalg.jl")
include("model/quad.jl")
include("ir/orbit_build.jl")
include("ir/kernel_rows.jl")
include("ir/top_kernel.jl")

include("passes/passes.jl")
include("passes/gram_basis.jl")
include("passes/cancellation.jl")
include("passes/symmetry.jl")
include("passes/wedderburn.jl")
include("passes/orbit_support.jl")
include("passes/scaling.jl")
include("passes/gram_scaling.jl")
include("passes/symmetry_blocks.jl")
include("passes/homogenise.jl")
include("passes/ideals.jl")
include("passes/linear_symmetry.jl")
include("passes/free_homogeneous.jl")
include("passes/term_sparsity.jl")
include("passes/forced_zeros.jl")
include("passes/param_faces.jl")

include("lower.jl")
include("compile.jl")
include("rescale.jl")
include("replay.jl")
include("shifted.jl")
include("trace_threshold.jl")
include("macros.jl")
include("check.jl")
include("quasiconvex.jl")

@doc """
    run_pass!(pass, ir::ProblemIR)

Apply one compiler pass in place. A custom pass implements this method for
its subtype of [`AbstractPass`](@ref). Use [`reparametrize!`](@ref) to compose
the exact decision lift when reducing the decision space.
""" run_pass!

# modelling API
export AuxModel, state!, time!, auxfunction!, condition!, symmetry!, set_passes!
export replay_dropped, dropped_rows_ok
export QuadraticDynamics, PolyDynamics, SignedPerm, SignSymmetry, LinearAction
export Poly, Span, Bernstein, ⊕, ⊗
export Lie, ∂t, at
export FreeSet, BasicSet, Ball, Interval
export compile!, compile_ir, compiled, stats, report, gram_values, coefficients, polynomial,
    set_condition_parameter!, condition_parameter
export @state, @timevar, @auxfunction, @condition
export quad, gram_margin!, forced_zeros!, @forced_zeros, Equilibria, QExt, check_certificate, minimize_parameter!, set_gram_scales!, gram_scales_from, gram_transforms_from
# compiler / pass API
export ProblemIR, ConditionIR, GramBlock, AbstractPass, run_pass!, default_passes, reparametrize!,
    CheckSymmetry, Cancellation, GramBasis, SymmetryBlocks, SignBlocks, Scaling, ForcedZeros, ParamFaces, TermSparsity
# fibres, homogenisation, ideals
export fibre!, @fibre, Tangent, Compound, ProjectiveSphere, fibre_domain, growth, q,
    Homogeneous, Even, Forced, forcing_circle, Homogenise, IdealReduce
# shifted spectrum, invariant sub-bundles, a posteriori checks (shifted.jl)
export FreeHomogeneous, Subbundle, subbundle_basis, conserved_two_forms, primitive_subbundle, shifted_spectrum_bound,
    shifted_feasibility, shifted_workspace, shifted_feasibility!, shifted_resolve!, certificate_check, trace_threshold_bound

end
