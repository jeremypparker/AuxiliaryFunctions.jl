# API reference

```@meta
CurrentModule = AuxiliaryFunctions
```

```@index
```

## Module

```@docs
AuxiliaryFunctions
```

## Model and dynamics

```@docs
AuxModel
state!
time!
auxfunction!
condition!
condition_parameter
set_condition_parameter!
symmetry!
set_passes!
QuadraticDynamics
PolyDynamics
SignedPerm
SignSymmetry
@state
@timevar
@auxfunction
@condition
```

## Ansätze, operators and domains

```@docs
Poly
Span
Bernstein
⊕
⊗
Lie
∂t
at
FreeSet
BasicSet
Ball
Interval
```

## Compilation and results

```@docs
compile!
compile_ir
compiled
stats
report
gram_values
coefficients
polynomial
replay_dropped
dropped_rows_ok
check_certificate
```

## Gram constraints and search

```@docs
quad
gram_margin!
forced_zeros!
@forced_zeros
Equilibria
QExt
minimize_parameter!
set_gram_scales!
gram_scales_from
gram_transforms_from
```

## Fibres and spectrum bounds

```@docs
fibre!
@fibre
Tangent
Compound
ProjectiveSphere
fibre_domain
growth
q
Homogeneous
Even
Forced
forcing_circle
Subbundle
subbundle_basis
conserved_two_forms
primitive_subbundle
shifted_spectrum_bound
shifted_feasibility
shifted_workspace
shifted_feasibility!
shifted_resolve!
certificate_check
trace_threshold_bound
```

## Intermediate representation and passes

```@docs
ProblemIR
ConditionIR
GramBlock
AbstractPass
run_pass!
default_passes
reparametrize!
CheckSymmetry
Cancellation
GramBasis
SymmetryBlocks
SignBlocks
Scaling
ForcedZeros
ParamFaces
Homogenise
IdealReduce
FreeHomogeneous
TermSparsity
```
