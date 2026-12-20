# Compiler and passes

## From model to solution

1. **Model.** Declare dynamics and auxiliary functions on an [`AuxModel`](@ref). `condition!` records polynomial identities and inequalities over semialgebraic sets. JuMP holds scalar and PSD decisions, parameters and objectives.
2. **Intermediate representation.** [`compile_ir`](@ref) builds sparse affine maps from decisions to monomial coefficients. The coefficients are rational, including the exact binary values of floating-point input. Use fractions such as `8 // 3` for exact non-dyadic coefficients. The IR stores a lift from reduced to original decisions. Non-diagonal signed permutations produce orbit-representative rows during the build.
3. **Reduction.** The pass pipeline transforms the coefficient maps and builds Gram bases. Structural operations use rational or finite-field arithmetic where supported. Symmetry-adapted basis vectors in `SymmetryBlocks` use `Float64`.
4. **Lower and solve.** [`compile!`](@ref) adds MOI equality and PSD constraints. It converts exact coefficients to `Float64` and equilibrates rows by powers of two. JuMP calls this automatically on the first solve. Lowering can drop rows that are dependent modulo a prime. The optimize hook replays those rows numerically and re-solves with all rows if the replay fails.
5. **Inspect and check.** Use `stats(m)` and `report(m)` to inspect the compiled problem. Use `value(V)` to recover a numerical auxiliary function and `gram_values(m, i)` to inspect the solver's Gram variables for condition `i`. [Checking certificates](@ref) explains the numerical screen and its coverage.

## Default passes

**CheckSymmetry** checks exact invariance of the coefficient columns and domain generators under the declared symmetries. The IR builder also checks equivariance for non-diagonal symmetry.

**Homogenise** replaces eligible conditions even in the projective fibre variables by homogeneous forms, eliminating the unit-sphere multiplier.

**IdealReduce** uses exact polynomial normal forms for eligible domain equalities with pairwise coprime leading monomials. Remaining equalities can use free polynomial multipliers.

**Cancellation** identifies rows outside the reachable Gram span and eliminates the corresponding linear constraints through an exact affine kernel. It also handles multiplier-free polynomial equalities.

**GramBasis** picks the SOS bases. For global conditions it uses an outer approximation of half the Newton polytope [Reznick1978](@cite) and prunes basis elements forced to have zero diagonal [Lofberg2009](@cite). For conditions on sets it respects the degree budgets of the localizers and any applicable structure.

**SymmetryBlocks** builds smaller character or Wedderburn blocks for declared signed permutations that move variables [GatermannParrilo2004](@cite). It works with the orbit-representative rows constructed earlier. Groups with a [`LinearAction`](@ref) generator use Wedderburn blocks and exact projection onto independent coefficient rows, including after ideal reduction. See [Linear symmetry in the Hénon–Heiles system](@ref).

**SignBlocks** splits the remaining monomial Gram bases by sign symmetry, computed exactly from support parities over GF(2).

**Scaling** applies power-of-two variable scaling and balances decision columns to improve conditioning. The solver can also retry a stalled solve with scales estimated from a returned Gram diagonal.

**ForcedZeros** restricts Gram matrices to faces determined by verified common zeros supplied through `forced_zeros!`. This is a form of facial reduction [PermenterParrilo2018](@cite). Orbit-representative rows are unsupported by this pass when forced-zero hints are present.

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

## Term sparsity (opt-in)

[`TermSparsity`](@ref) is a TSSOS-style pass [WangMagronLasserre2021](@cite). [WangEtAl2023](@citet) extend term sparsity to SOS problems from dynamical systems. It is not in `default_passes()`. Insert it after `SignBlocks` and before `Scaling` and `ForcedZeros`.

For each Gram block it builds the *term-sparsity graph*: two basis monomials β, γ are adjacent when g·β·γ (g the block's localiser, reduced modulo ideal-mode equalities) has a monomial in the current support. The support starts from the data (constant column, columns of JuMP scalars, squares of the basis, equality-multiplier products). The coefficients of V and other unknowns are kept only once their column touches the support, and then their whole support joins it. Decisions never kept are fixed to zero. Each step adds the products inside every new block to the support, for `steps` steps or until nothing changes.

* `mode = :block` uses connected components. At stabilisation the bound **equals** the dense one: rows outside the final support see only off-block Gram entries and dropped decisions, so zeroing them maps any dense certificate to a sparse one. With a finite `steps` it is a valid but possibly weaker bound. The bound improves monotonically with `steps`.
* `mode = :chordal` uses the maximal cliques of a minimum-degree chordal extension [WangMagronLasserre2021Chordal](@cite), as in chordal correlative sparsity [WakiEtAl2006](@cite). Cliques overlap and the pass is **lossy**: valid, possibly weaker bounds. Lossy runs are flagged in the pass log, in `report(m)` and in `stats(m).lossy`.

The components of the block closure always refine the sign-symmetry classes, so `:block` only helps where `SignBlocks` misses structure. On Lorenz-96 and on Kuramoto–Sivashinsky it finds nothing new. On Kolmogorov flow without declared symmetries it recovers a wave-number grading exactly, but declaring the symmetries is faster still. The chordal mode helps when the dynamics *and* the ansatz of V are local and V has low degree. With large overlapping cliques it can be slower than the dense problem. The chordal mode on a chain of Lorenz units:

```jldoctest termsparsity
julia> using AuxiliaryFunctions, JuMP

julia> n = 4; m = AuxModel();

julia> x = state!(m, PolyDynamics(3n) do y   # an open chain of Lorenz units coupled through x
           X(i) = y[3i-2]; Y(i) = y[3i-1]; Z(i) = y[3i]
           reduce(vcat, [[10 * (Y(i) - X(i)) + sum(X(j) - X(i) for j in (i - 1, i + 1) if 1 <= j <= n) + (i == 1 ? 1 : 0),
                          28 * X(i) - Y(i) - X(i) * Z(i), X(i) * Y(i) - 8 // 3 * Z(i)] for i in 1:n])
       end);

julia> V = auxfunction!(m, :V, Poly(x; deg = 1:2)); @variable(m, B);

julia> condition!(m, B - x[3] - Lie(V) >= 0);

julia> with(ts...) = [default_passes()[1:7]; ts...; default_passes()[8:end]];   # after SignBlocks

julia> blocks(ir) = sort([length(b.basis) for b in ir.conditions[1].blocks]);

julia> blocks(compile_ir(m; passes = with()))
1-element Vector{Int64}:
 13

julia> blocks(compile_ir(m; passes = with(TermSparsity())))      # exact: one component
1-element Vector{Int64}:
 13

julia> blocks(compile_ir(m; passes = with(TermSparsity(mode = :chordal))))   # lossy: overlapping cliques
8-element Vector{Int64}:
 3
 3
 3
 3
 6
 6
 6
 6
```

`unknowns = :generic` keeps the full ansatz and uses the generic support instead of iterating the supports of the unknowns. The pass throws an `ArgumentError` on symmetry-adapted blocks, orbit-representative rows (non-diagonal symmetries) and forced-zero face blocks. To combine it with a non-diagonal symmetry, build the model without declaring the symmetry. `check_certificate` and the lowering treat overlapping clique blocks like any other blocks.
