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

**Orbit-representative rows (built in).** If a declared generator moves
variables (is not a pure sign change), `build_ir` builds every condition directly
on orbit representatives (`src/ir/orbit_build.jl`): `c.monos` holds only the
smallest monomial of each consistent orbit, `c.info[:orbit_rows] = true` and
`c.info[:orbit_group] = G::SymGroup` (`src/core/group.jl`: enumerated group,
`canon(G, m) → (rep, sign, orbitsize)`). Columns are computed from small seeds
(e = φ·R(seed), op(e) = φ·R(op(seed))), so neither the full Lie(V) nor full
orbits of rows are ever formed. Equivariance of the dynamics and invariance of
all known data and sets are checked exactly at build time. Passes that need the
whole support use `full_support(c)` (orbit closure) or work orbit-aware
(`orbit_newton_basis`, `condition_vars` closes variables under G). **A pass that
reads `c.monos`/`c.A` must expect representative rows when `:orbit_rows` is set.**
Diagonal-only groups keep the old behaviour (all consistent monomials are rows).

**Orbit mode.** If `c.info[:orbit_gens]` is set (by `SymmetryBlocks` or the build), every
block's Gram matrix is group-invariant, so the identity is emitted only on
orbit representatives (the smallest monomial of each sign-consistent orbit;
inconsistent orbits carry no invariant coefficient), and each λ_k is an
invariant orbit sum. Blocks with `U` contribute Float64 coefficients; rows
holding such coefficients are kept without the exact dependency check.
Monomial blocks (`U === nothing`) in orbit mode need not be invariant: the
lowering matches the orbit average R(σ) at each representative (each product
landing on orbit O contributes sign/|O|), which is exact. Blocks with
`ncomp = d > 1` (non-abelian irreps of dimension d) stand for Σᵢ Uᵢ H Uᵢ* with
one shared H, Uᵢ = U[:, (i-1)k+1:ik].

**Lowering extras.** Rows are equilibrated by powers of two. After a stalled
solve (SLOW_PROGRESS, NUMERICAL_ERROR, …) the optimize hook rescales the IR
exactly from the stalled Gram diagonal (x = 2^u y with Q_ββ·2^{2u·β} ≈ 1),
re-lowers and re-solves (`src/rescale.jl`; `aux(m).options[:rescale_retries]`,
default 2).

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
| `Cancellation` | (lean: `kernel_of_rows` reads the rows straight from CSC into flat mod-p rows; verified exactly on A·K; reduced decisions used by no condition and only by aux coefficients are fixed to 0) rows of a `:ge` condition that no Gram product can reach (Newton basis, or degree > D with localisers), and all rows of multiplier-free `:eq` conditions, are linear constraints on the decisions; their exact affine kernel (mod-p elimination, rational reconstruction, exact verification) reparametrises the decisions; iterated to a fixpoint | yes |
| `GramBasis` | free conditions: outer half-Newton-polytope basis (per-variable/degree box + random weights) with iterated zero-diagonal pruning; conditions on sets: full bases of degree ⌊(D − deg g_j)/2⌋ | yes (outer approximation) |
| `SymmetryBlocks` | for a declared group of signed permutations with at least one non-diagonal generator. *Abelian*: per-orbit character vectors (Float64 joint eigenvectors), one block per character (non-real pairs as one Hermitian block). *Non-abelian*: isotypic (Wedderburn) decomposition `isotypic_blocks` (`wedderburn.jl`): one block per irrep type with shared H across its d components (`ncomp`), real/complex/quaternionic types. Switches the condition to orbit mode | exact in exact arithmetic; the change of basis is Float64 |
| `SignBlocks` | (skips conditions already adapted by `SymmetryBlocks`) computes the sign-symmetry group of each condition exactly over GF(2) (the kernel of the support's parity vectors) and splits every Gram block by character | yes |
| `Scaling` | power-of-two variable scaling x = S·y (rows × s^α, localisers rescaled) with automatic scales from a short simulation (`:auto`), analytic Gram-diagonal estimates (`:gram`) or given log2 scales, then power-of-two column balancing of the reduced decisions | yes (equivalent problem) |
| `ForcedZeros` | (after `Scaling`; points from `forced_zeros!(m, Equilibria())` or explicit points, mapped through the scales) common zeros of every column of a `:ge` condition force σ to vanish there: each monomial block gets an exact face basis `F` (kernel of the evaluation functionals, entries in ℚ or ℚ(√s)), so σ = (F m)ᵀ X (F m). Skips symmetry-adapted blocks; **throws** on orbit-representative rows | yes (exact face) |
| `TermSparsity` | (opt-in, not in `default_passes`; after `SignBlocks`, before `Scaling`/`ForcedZeros`) TSSOS term-sparsity graph per Gram block (β ~ γ iff g·β·γ, normal-formed, meets the support), with the supports of the unknowns iterated jointly (a reduced decision is kept once its column touches the support; never-kept decisions fixed to 0). `:block`: connected components; `:chordal`: maximal cliques of a minimum-degree chordal extension (overlapping blocks). `steps` support-extension steps or to stabilisation. Throws on `U`/orbit/face blocks | `:block` at stabilisation: yes (equal optimum); otherwise **lossy** (logged `lossy = true`, `stats(m).lossy`) |
| `ParamFaces` | exposing vectors for user PSD matrices from rows dropped for every parameter value; applied to the JuMP model once by `post_lower!` | yes |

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
GramBasis, SymmetryBlocks, SignBlocks, Scaling, ForcedZeros, ParamFaces.

## Feature interactions (after merging `scale`, `lyap`, `period`)

`GramBlock(localiser, basis, U, hermitian, ncomp, F)`: `ncomp` (Wedderburn
components sharing one H) and `F` (forced-zero face basis) are independent
fields; the 2-, 4- and 5-argument (`ncomp`) constructors set `F = nothing`, and
`ForcedZeros` sets `F` in place. `blocksize` is `size(F, 1)` for face blocks.

| combination | status |
|---|---|
| orbit rows × Homogenise / IdealReduce | both passes skip conditions when a non-diagonal symmetry is declared |
| orbit rows × Gram margin | monomial blocks: t is lowered with the same orbit-average weights as the diagonal Gram entries (exact). Symmetry-adapted (`U`) blocks: error |
| orbit rows × ForcedZeros | `ArgumentError` (rows hold one coefficient per orbit; no averaged face lowering yet); the lowering also refuses face blocks in orbit mode |
| face blocks × ideal normal forms | error (unchanged from `period`) |
| row equilibration × Parameter rows | the per-row power-of-two factor is applied to the base and parameter parts recorded for `refresh_bilinear!` (`MOI.MultirowChange` / `VectorConstantChange`) |
| rescale-and-retry (`relower!`) × `post_lower!` | `unlower!` deletes the margin normalisation; `post_lower!` re-adds it on the new Gram variables; `ParamFaces` act on user variables and are applied once; the bilinear elimination is rebuilt (already-deleted coupling constraints are skipped). `rescale!` maps face bases `F ← F·diag(2^{u·β})`. Retry is **off by default** when a Gram margin or bilinear coupling is present (those drivers search on t and `check_certificate`, not on the status); set `aux(m).options[:rescale_retries]` to enable |
| Cancellation × row transforms | Cancellation works on `c.A` after `C ← R·C, A ← R·A`, so its kernel is that of the transformed rows (no extra handling needed) |
| `check_certificate` × orbit rows | not covered: listed in `coverage.skipped`, so `screened` is false |

## Soundness guards (review 28 §A3)

* **Dropped rows.** `lower!` drops rows dependent *mod p*; that does not certify
  rational dependence. Dropped rows are stored (with their parameter parts) and
  `replay_dropped(m)` re-evaluates them after every solve (in the optimize hook, so
  also after parameter updates). A violated row triggers a re-lowering with every
  row kept (`ir.options[:drop_dependent_rows] = false`).
* **Forced zeros.** A rational face basis that vanishes at y = a + b√s also vanishes
  at its conjugate, so `ForcedZeros` uses an irrational zero only when the conjugate
  is admissible for that block too (localisers ≥ 0, and > 0 for a localiser block);
  otherwise the zero is skipped (`skipped_conj` in the log).
* **`check_certificate`** returns `screened` (not `trusted`) and `coverage`; it
  solves one joint correction over all covered conditions (shared V), and
  `screened` requires full coverage.

## Useful helpers

* `support(c)`, `support_rows(c)`, `condition_vars(c)`, `isfree(c)`, `cert_degree(c, S)`
* `gram_bases(c)` → candidate blocks, multiplier bases, and a reachability test
* `exact_kernel(L)` → affine kernel parametrisation of `L·[1; z] = 0`, verified exactly
* `Echelon`, `echelon_insert!`, `kernel_modp`, `independent_rows` (mod-p sparse elimination)
* `act(g, m)`, `act(g, p)`, `reynolds(gens, p)`, `mono_orbit` (signed permutations)
* `monomials_of`, `submonos`, `exponents`, `monomul`, `quotient` (packed monomials)
* operator kernels: `lie_mono!`, `diff_mono!`, `subst_mono!`, `apply_op`
