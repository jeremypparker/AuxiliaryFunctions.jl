# Compiler and passes

## Leading-degree kernels

Before building decision tables, the compiler looks for an inequality with
residual `a * Lie(V) + R`, where `a` is a nonzero constant, `V` is declared
with a state-only `Poly` ansatz, and `R` consists of known and scalar-decision
polynomial terms. The condition must hold on the whole state space or on a
cylinder over a sphere in separate variables. A parametric slope may contribute
known and scalar-decision terms, with a degree bound valid for all parameter
values.

Let `f_r` be the highest homogeneous part of the state field and `V_d` the
highest remaining homogeneous part of the auxiliary function. When the only
possible term of state degree `D = d + r - 1` is `a * Lie_fᵣ(V_d)`, evaluate
the residual at `t*x` for a fixed point of the other variables, divide by
`t^D`, and take `t → +∞`. The resulting form must be nonnegative at every
`x`. An odd form changes sign under `x → -x`, so it must vanish. For even
`D`, the compiler makes the same deduction only if it verifies
`div(f_r) = 0` and `x ⋅ f_r = 0`. The divergence theorem gives zero
integral of `Lie_fᵣ(V_d)` on the unit ball, forcing the nonnegative form to
vanish there and hence identically. Once a degree is treated, a smaller degree
can be treated only if all competing terms, including the Lie derivatives of
higher-degree kernel elements under the lower parts of the field, lie strictly
below its candidate leading degree. Every feasible certificate already
satisfies these equations.

The compiler streams homogeneous Lie columns and uses exact singleton rows
where available. In the remaining sparse system a modular rank supplies a lower
bound on the rational rank, and exact verification of a rational basis with
independent free coordinates proves the matching upper bound. Declared
signed-permutation symmetries use invariant orbit coordinates after exact
equivariance checks. For a transitive cyclic generator, only monomials
divisible by a fixed state variable need to be visited to find the orbits.

State localisers, state ideals, general fibre ansätze, linear actions,
parameter-dependent Lie terms and Gram margins can leave this step
inapplicable. A negative Gram margin can allow an indefinite Gram matrix. The compiler
keeps the original ansatz whenever the hypotheses, arithmetic or work budget
prevent certification. The sphere-cylinder argument applies directly on the
sphere, so it composes with [`Homogenise`](@ref), which handles the
certificate representation later. Other conditions sharing `V` can still
use localisers, ideals or parameter updates.

Use `AuxModel(...; top_kernel = false)` or `compile_ir(m; top_kernel = false)`
for a baseline. `report(m)` and `stats(m).top_kernel` record the proof status
and the initial decision counts before and after the restriction, including
the usual symmetry reduction in both counts.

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
