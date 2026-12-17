# Compiler passes: the IR and the hook

This is the contract for pass authors (symmetry/Wedderburn, Newton faces, forced
zeros, ideals, fibres, …). Read `src/ir/ir.jl` alongside it.

## The IR (`ProblemIR{T,B}`)

`compile_ir(m)` builds the IR from the operator-level model and runs the passes;
`compile!(m)` then lowers it to MOI. Nothing in the IR refers back to the user's
expressions.

* `T` is the exact coefficient type: `Rational{Int}`, or `Rational{BigInt}` after
  an overflow (the whole build is redone). Do structure decisions in `T` or
  `ModP` (`src/core/modp.jl`), never in Float64.
* `B` is the packed-monomial slot width (`PackedMono{B}`: 16 → degree ≤ 8,
  8 → degree ≤ 16, 4 → degree ≤ 32).

**Decisions.** Original decisions `d ∈ T^N`. `d[1]` is the constant 1; then the
coefficients of every ansatz element (after Reynolds averaging over declared
symmetries) and every JuMP scalar that appears in a condition. `ir.dec` says
which is which (`kind ∈ (:one, :aux, :scalar)`, the JuMP variable, the
function/element index).

**Lift.** `ir.H :: SparseMatrixCSC{T}` of size `N × (1+nz)`, with
`d = H·[1; z]` and `H[1,:] = e₁ᵀ`. Column 1 is the affine offset; columns 2..
are the reduced decisions that become JuMP variables. Passes reduce the
decisions only through

```julia
reparametrize!(ir, K)     # K ∈ T^{(1+nz) × (1+nz′)}, K[1,:] = e₁ᵀ;  H ← H·K, A_c ← A_c·K
```

so the lift is always available for value recovery and for the verifier.

**Conditions** (`ir.conditions :: Vector{ConditionIR{T,B}}`). For condition c:

| field | meaning |
|---|---|
| `monos` | row monomials (packed), shared by `C` and `A` |
| `C` | exact map from original decisions to coefficients: p_c = Σ_α x^α · (C[α,:]·d) |
| `A` | reduced map, `A = D_s · C · H` (D_s = diag(s^α) only after `Scaling`) |
| `sense` | `:ge` (p ≥ 0 on the set) or `:eq` (p ≡ 0) |
| `localisers` | g_j ≥ 0, Putinar multipliers σ_j·g_j |
| `equalities` | h_k = 0, free polynomial multipliers λ_k·h_k |
| `degree` | certificate degree D (0 = automatic: even ceiling of the largest degree) |
| `blocks` | `GramBlock(localiser, basis, U, hermitian)`: localiser 0 is σ₀; set by `GramBasis`, split by `SignBlocks`. `U === nothing` means a monomial block (Gram matrix Q over `basis`); otherwise the block's Gram matrix is `U·H·U*` with `H ⪰ 0` of size `size(U,2)` (`blocksize(b)`), and `hermitian` means H is complex Hermitian and the block also stands for its conjugate (σ gets 2·Re) |
| `eqmults` | monomial basis of each λ_k |
| `info` | free-form per-condition metadata |

`support(c)` is the generic support (rows of `A` not identically zero);
`condition_vars(c)` the variables involved. Rows are never deleted from
`monos`/`C`; zero rows of `A` are ignored.

**What lowering emits** (`src/lower.jl`): for each condition, the identity

  A·[1; z] − Σ_blocks Σ_{a≤b} (2 − δ_ab)·g_j·m_a·m_b·Q_ab − Σ_k Σ_β h_k·x^β·λ_kβ = 0

coefficient by coefficient, as one `VectorAffineFunction ∈ Zeros` after exactly
dependent rows are removed (singleton-column peeling, then elimination mod
p = 2⁶¹−1 on the remaining core). Gram blocks are `PSD` variables (size 1:
nonnegative scalars). Exact data are rounded to Float64 once, here.

**Orbit mode.** If `c.info[:orbit_gens]` is set (by `SymmetryBlocks`), every
block's Gram matrix is group-invariant, so the identity is emitted only on
orbit representatives (the smallest monomial of each sign-consistent orbit;
inconsistent orbits carry no invariant coefficient), and each λ_k is an
invariant orbit sum. Blocks with `U` contribute Float64 coefficients; rows
holding such coefficients are kept without the exact dependency check. A pass
that sets `:orbit_gens` must leave every block invariant.

## Writing a pass

```julia
struct MyPass <: AbstractPass
    # options
end
function AuxiliaryFunctions.run_pass!(p::MyPass, ir::ProblemIR)
    t0 = time_ns()
    # … read ir.conditions[i].A / monos / localisers; build an exact K …
    reparametrize!(ir, K)                       # and/or edit c.blocks, c.localisers, …
    AuxiliaryFunctions.log!(ir, "MyPass", (time_ns() - t0) / 1e9, "what happened"; data...)
end
```

Install it with `set_passes!(m, [CheckSymmetry(), MyPass(), Cancellation(), GramBasis(), SymmetryBlocks(), SignBlocks(), Scaling()])`
or by editing `default_passes()`. Rules:

1. **Exact.** A pass may not change the optimum over the chosen cone, unless it
   says `lossy` in its log summary and is off by default.
2. **Lifts only through `reparametrize!`** (or by restricting Gram bases /
   adding exactly implied structure). Never rewrite `C`.
3. **Order matters.** Gram bases are computed by `GramBasis` from the current
   support; passes that shrink the decision space belong before it. Passes that
   act on blocks (isotypic splitting, face restriction of Gram bases, forced
   zeros) run after `GramBasis` and before `Scaling`. If you change a block's
   basis to a non-monomial basis, set `U` (see `SymmetryBlocks`); `lower.jl`
   currently lowers `U`-blocks only in orbit mode.
4. **Log once** with `log!`; put machine-readable results in `data` (they are
   kept in `ir.log`, shown by `report(m)`, and summarised in benchmark notes).

## Built-in passes

| pass | what it does | exact? |
|---|---|---|
| `Homogenise` | (fibres, report 14 §1) a `:ge` condition with an equality ±(1 − Σ_{i∈Z} z_i²) whose rows are all even in Z, and whose other generators avoid Z, is replaced by the homogeneous biform Σ_j p_j q^{(D−j)/2}: the sphere equality and its multiplier disappear. Sets `info[:homogeneous] = (vars, degree)` and `info[:structured]`. Skipped with non-diagonal symmetries | yes (equivalent cone; row transform) |
| `IdealReduce` | equalities whose graded leading monomials are pairwise coprime (a Gröbner basis, e.g. any single equality) are imposed by normal forms: rows reduced, `info[:ideal]`, `info[:ideal_leads]`; Gram bases standard monomials; lowering reduces Gram products (`ideal_reducer`). Skipped with non-diagonal symmetries | yes (weakly better than capped multipliers) |
| `CheckSymmetry` | verifies every declared `SignedPerm` leaves every reduced column, localiser and equality invariant (throws otherwise). The ansatz was Reynolds-averaged at build time (`symmetrize_table`), which this check justifies | yes |
| `Cancellation` | rows of a `:ge` condition that no Gram product can reach (Newton basis, or degree > D with localisers), and all rows of multiplier-free `:eq` conditions, are linear constraints on the decisions; their exact affine kernel (mod-p elimination, rational reconstruction, exact verification) reparametrises the decisions; iterated to a fixpoint | yes |
| `GramBasis` | free conditions: outer half-Newton-polytope basis (per-variable/degree box + random weights) with iterated zero-diagonal pruning; conditions on sets: full bases of degree ⌊(D − deg g_j)/2⌋ | yes (outer approximation) |
| `SymmetryBlocks` | for a declared *abelian* group of signed permutations (at least one non-diagonal generator; skipped otherwise): closes each basis under the group, splits it orbit by orbit into character vectors (Float64 joint eigenvectors), one block per character (non-real character pairs as one Hermitian block), and switches the condition to orbit mode | exact in exact arithmetic; the change of basis is Float64 |
| `SignBlocks` | (skips conditions already adapted by `SymmetryBlocks`) computes the sign-symmetry group of each condition exactly over GF(2) (the kernel of the support's parity vectors) and splits every Gram block by character | yes |
| `Scaling` | power-of-two variable scaling x = S·y (rows × s^α, localisers rescaled) with automatic scales from a short simulation, then power-of-two column balancing of the reduced decisions | yes (equivalent problem) |

## Row transforms (Homogenise, IdealReduce)

These two passes change a condition into an *equivalent* one by an exact row
transform R: `C ← R·C`, `A ← R·A`, `monos ←` the new rows. This is the one
allowed exception to "never rewrite C"; each transform is appended to
`c.info[:row_transforms]` (`(:homogenise, Z, D)` or `(:normal_form, idx, leads)`)
so a verifier can map the final identity back: the original polynomial equals the
transformed one modulo (q − 1), respectively the ideal. Run them before
`Cancellation`.

`c.info[:structured] = true` makes `gram_bases` delegate to
`structured_gram_bases` (`passes/ideals.jl`): per Putinar block, monomials of
total degree ≤ (D − deg g_j)/2 with exact z-degree D_z/2 on homogeneous sphere
variables, half-Newton bounds in the directions no generator involves (free
variables; box and random weights, only without localisers), and standard
monomials of the ideal. `eqmults` of ideal-mode equalities are empty.

The default order is now CheckSymmetry, Homogenise, IdealReduce, Cancellation,
GramBasis, SymmetryBlocks, SignBlocks, Scaling.

## Useful helpers

* `support(c)`, `support_rows(c)`, `condition_vars(c)`, `isfree(c)`, `cert_degree(c, S)`
* `gram_bases(c)` → candidate blocks, multiplier bases, and a reachability test
* `exact_kernel(L)` → affine kernel parametrisation of `L·[1; z] = 0`, verified exactly
* `Echelon`, `echelon_insert!`, `kernel_modp`, `independent_rows` (mod-p sparse elimination)
* `act(g, m)`, `act(g, p)`, `reynolds(gens, p)`, `mono_orbit` (signed permutations)
* `monomials_of`, `submonos`, `exponents`, `monomul`, `quotient` (packed monomials)
* operator kernels: `lie_mono!`, `diff_mono!`, `subst_mono!`, `apply_op`
