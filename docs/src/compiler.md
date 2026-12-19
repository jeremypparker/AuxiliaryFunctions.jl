# Compiler and passes

## From model to solution

1. **Model.** Declare dynamics and auxiliary functions on an [`AuxModel`](@ref). `condition!` records polynomial identities and inequalities over semialgebraic sets. JuMP holds scalar and PSD decisions, parameters and objectives.
2. **Intermediate representation.** [`compile_ir`](@ref) builds sparse affine maps from decisions to monomial coefficients. The coefficients are rational, including the exact binary values of floating-point input. Use fractions such as `8 // 3` for exact non-dyadic coefficients. The IR stores a lift from reduced to original decisions. Non-diagonal declared symmetries produce orbit-representative rows during the build.
3. **Reduction.** The pass pipeline transforms the coefficient maps and builds Gram bases. Structural operations use rational or finite-field arithmetic where supported. Symmetry-adapted basis vectors in `SymmetryBlocks` use `Float64`.
4. **Lower and solve.** [`compile!`](@ref) adds MOI equality and PSD constraints. It converts exact coefficients to `Float64` and equilibrates rows by powers of two. JuMP calls this automatically on the first solve. Lowering can drop rows that are dependent modulo a prime. The optimize hook replays those rows numerically and re-solves with all rows if the replay fails.
5. **Inspect and check.** Use `stats(m)` and `report(m)` to inspect the compiled problem. Use `value(V)` to recover a numerical auxiliary function and `gram_values(m, i)` to inspect the solver's Gram variables for condition `i`. [Checking certificates](@ref) explains the numerical screen and its coverage.

## Default passes

**CheckSymmetry** checks exact invariance of the coefficient columns and domain generators under the declared symmetries. The IR builder also checks equivariance for non-diagonal symmetry.

**Homogenise** replaces eligible conditions even in the projective fibre variables by homogeneous forms, eliminating the unit-sphere multiplier.

**IdealReduce** uses exact polynomial normal forms for eligible domain equalities with pairwise coprime leading monomials. Remaining equalities can use free polynomial multipliers.

**Cancellation** identifies rows outside the reachable Gram span and eliminates the corresponding linear constraints through an exact affine kernel. It also handles multiplier-free polynomial equalities.

**GramBasis** picks the SOS bases. For global conditions it uses an outer approximation of half the Newton polytope and prunes basis elements forced to have zero diagonal. For conditions on sets it respects the degree budgets of the localizers and any applicable structure.

**SymmetryBlocks** builds smaller character or Wedderburn blocks for declared signed permutations that move variables. It works with the orbit-representative rows constructed earlier.

**SignBlocks** splits the remaining monomial Gram bases by sign symmetry, computed exactly from support parities over GF(2).

**Scaling** applies power-of-two variable scaling and balances decision columns to improve conditioning. The solver can also retry a stalled solve with scales estimated from a returned Gram diagonal.

**ForcedZeros** restricts Gram matrices to faces determined by verified common zeros supplied through `forced_zeros!`. Orbit-representative rows are unsupported by this pass when forced-zero hints are present.

**ParamFaces** uses linear rows eliminated for all parameter values to identify exposed faces of user PSD matrices.

## Choosing passes

Set passes before the first compilation. To disable initial state and decision scaling, remove `Scaling` from the default list. Row equilibration is part of lowering and still applies.

```jldoctest
julia> using AuxiliaryFunctions

julia> m = AuxModel();

julia> passes = filter(p -> !(p isa Scaling), default_passes());

julia> set_passes!(m, passes);

julia> any(p -> p isa Scaling, passes)
false
```

Pass order matters. Keep `GramBasis` when solving SOS inequalities, apply support reductions before it, and apply Gram-block reductions after it. For a one-off IR inspection, pass `passes` directly to `compile_ir`. Removing `SymmetryBlocks` disables adapted blocks. To disable orbit-representative rows as well, build the model without declaring the non-diagonal symmetry.

The opt-in [`FreeHomogeneous`](@ref) pass marks conditions with homogeneous degree in variables absent from the domain generators. The shifted metric helpers install it automatically where needed.
