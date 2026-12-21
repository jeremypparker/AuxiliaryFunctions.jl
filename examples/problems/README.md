# Example problems: data format

Each file `examples/problems/<name>.jl` is plain Julia with **no package
dependencies** (no DynamicPolynomials, no SumOfSquares, no AuxiliaryFunctions).
It `include`s [`common.jl`](common.jl) and defines one constructor

```julia
<name>(; size and degree keywords...) -> NamedTuple   # the "problem"
```

`naive/` and `aux/` both build their models from this NamedTuple, so the two
methods always solve the same mathematical problem. Load with

```julia
include("examples/problems/lorenz96.jl")
P = lorenz96(n = 32, degree = 2)
```

Format version: `P.format == 1`. Fields may be **added** later; existing fields
will not change meaning.

## 1. Polynomials

A polynomial is a `Vector{Pair{Vector{Int},T}}` of terms
`monomial => coefficient`. A monomial is the **sorted multiset of variable
indices**: `[1,1,3] => 2//1` means `2 x₁² x₃`, and `Int[] => c` is the constant
`c`. This stays compact at n in the thousands. Coefficients are `Int` or
`Rational{Int}` (or `Rational{BigInt}`) whenever the data are exact; a
`Float64` coefficient appears only where the data are genuinely inexact and is
flagged in `P.notes`.

Terms are not required to be merged; use `canon(p)` from `common.jl` to sort
and merge them. Variables are numbered `1:P.nvars` (state first, then any
fibre variables, then time if present; see below).

## 2. Dynamics

`P.dynamics` is one of two forms.

**Quadratic form** (large n): `form = :quadratic`

```
f_i(x) = c[i] + Σ_(i,j,a)∈L  a·x_j + Σ_(i,j,k,b)∈B  b·x_j·x_k
```

```julia
(form = :quadratic, n,
 c :: Vector{T},                       # length n (dense, mostly zero)
 L :: Vector{Tuple{Int,Int,T}},        # (i, j, a)
 B :: Vector{Tuple{Int,Int,Int,T}})    # (i, j, k, b), j ≤ k, x_j x_k counted once
```

Entries may repeat (they add). Exactly one entry per `(i,j,k)` after
`canon_quadratic`.

**Term form** (small n, any degree): `form = :terms`

```julia
(form = :terms, n, f :: Vector{Poly})   # f[i] is the polynomial ẋ_i
```

`to_terms(dyn)` converts quadratic to term form; `eval_f(dyn, x)` evaluates
f in Float64; `lie(p, dyn)` returns the exact polynomial f·∇p (fine for
tests and small n; the naive chain uses DynamicPolynomials instead).

For problems with time (`P.time !== nothing`) the dynamics are autonomous in x
and time is a separate variable with index `P.time.index` (`ṫ = 1`).

## 3. Common fields

| field | meaning |
|---|---|
| `format` | `1` |
| `name` | problem id, e.g. `"lorenz96"`; equals the file name |
| `kind` | `:time_average`, `:barrier`, `:lyapunov` or `:period` (section 4) |
| `params` | NamedTuple of the constructor's keywords (sizes, degrees, physical parameters) |
| `n` | number of ODE state variables |
| `nvars` | number of polynomial variables (n + fibre + time) |
| `varnames` | `Vector{String}` of length `nvars` |
| `dynamics` | section 2; covers all `nvars` except time |
| `observable` | Φ, a Poly (time-average and Lyapunov kinds) |
| `direction` | `:upper` (minimise an upper bound) or `:lower` (maximise a lower bound) |
| `sets` | NamedTuple of named semialgebraic sets; each is `(ineq = Poly[], eq = Poly[])` meaning `{g ≥ 0 ∀g ∈ ineq, h = 0 ∀h ∈ eq}`. `sets.Ω` is the domain of the main condition; empty `ineq`/`eq` means all of ℝ^nvars |
| `degree` | the main ansatz degree d of V (total degree) |
| `ansatz` | NamedTuple with optional extra structure (explicit monomial lists, per-block degrees); empty `(;)` means "all monomials of degree ≤ degree" |
| `time` | `nothing`, or `(index, T)` for time-dependent problems on `[0, T]` |
| `conserved` | Vector of `(name, poly, by)`: `poly` is exactly conserved by the part `by ∈ (:quadratic, :all)` of f (`:quadratic` = only the B terms) |
| `symmetries` | metadata only (section 5) |
| `reference` | Vector of `(value, kind, source)`. A `:sharp` reference gives the known optimum. An `:attained` reference gives a value on a particular orbit or invariant set, or a conservative endpoint from its validation. For either kind, the benchmark checks a floor for upper bounds and a ceiling for lower bounds, using the stored values before display rounding. Published and historical solver bounds (`:bound`) and empirical estimates (`:estimate`) are for comparison only. |
| `notes` | free text |

## 4. The four kinds

All conditions are "polynomial ≥ 0 on a set"; the naive chain imposes them
with SOS + Putinar multipliers on the inequalities and free multipliers on the
equalities.

**`:time_average`**. Find V of degree ≤ `degree` and scalar B:
- `:upper`: `B − Φ − f·∇V ≥ 0` on `sets.Ω`, minimise B; then mean Φ ≤ B.
- `:lower`: `Φ + f·∇V − B ≥ 0` on `sets.Ω`, maximise B; then mean Φ ≥ B.

**`:barrier`** (finite-horizon bound on max Φ along trajectories; the
time-dependent barrier certificate with unsafe set `{Φ ≥ γ}`):
find V(t,x) of degree ≤ `degree` in (t,x) (including the constant monomial, which
matters here) and scalar γ with
- `γ − V(0,x) ≥ 0` on `sets.X0` (in x only),
- `V(t,x) − Φ(x) ≥ 0` on `sets.Ωt` (which includes `t(T−t) ≥ 0`),
- `−∂tV − f·∇V ≥ 0` on `sets.Ωt`;

minimise γ. Then Φ(x(t)) ≤ γ for all x(0) ∈ X0, t ∈ [0,T] (provided
trajectories stay in Ω, which `notes` justifies), i.e. V − γ is a barrier for
the unsafe set `{Φ > γ}`. `direction = :upper`.

**`:lyapunov`** (2510.14870 sphere projection). The data are already the
**augmented** system in variables (x, z): `dynamics` is ẋ = f(x),
ż = A_k(x) z − Φ_k z with `Φ_k = zᵀA_k(x)z`, `observable = Φ_k`,
`sets.Ω` contains `|z|² − 1 = 0` and any x-domain. So it is exactly a
`:time_average`, `:upper` problem; extra metadata in `P.fibre = (k, x_idx,
z_idx)`. `ansatz` carries the repo's parity-restricted monomial lists
`V`, and multiplier lists keyed by constraint.

*Optional `:lyapunov` extensions (format 1, added for P8; older consumers can ignore them):*
- `P.fibre` may carry, besides `(k, x_idx, z_idx)`: `subsets` (the lexicographic k-subsets
  indexing z), `A` (the m×m matrix of Polys A^[k](x), additive compound of Df), `f` (the base
  field ẋ = f(x), Polys in x only) and `Df` (n×n Polys). Then `dynamics` = (f, A z − Φ z)
  and `observable` = zᵀAz can be rebuilt from them, i.e. a driver can treat the problem as
  "base system + linear cocycle A(x)" instead of the expanded augmented polynomials.
- `ansatz.multipliers[i]` may carry `sos::Bool` (the multiplier is itself constrained SOS
  instead of free, as the repo's ball multiplier `rho2 ≥ 0`) and a `name`.
- `P.hamiltonian = (H, V, E, dof, q_idx, p_idx, J, ball_c, ball_R2)` for Hamiltonian base
  flows ẋ = J∇H on {H = E}; `conserved` then lists `H` with `by = :all`.
- `P.reversing`: generators `(name, perm, sign)` of **reversing** symmetries R (f(Rx) = −R f(x)),
  which map the problem to its time-reversed one (Φ ↦ −Φ); metadata only, they are not
  symmetries of the SOS program. Checked in `bench/test_problems.jl`.
- `P.spectrum`: structural facts about the LE spectrum (pairing, forced zero exponents)
  and the reference spectrum `lyapunov_exponents = (λ, sums, E, T, dt, n_ic)` (`sums[k]` = mean/sd/min/max of the top-k sum over initial conditions).

**`:period`** (2510.13650). Lower bound on the minimal period of UPOs.
For fixed C the feasibility problem is

```
C·Σ_b g_bᵀQ_b g_b − Σ_b (Lg_b)ᵀQ_b(Lg_b) + f·∇V − Σ_b s_bᵀP_b s_b ≡ 0,   Q_b, P_b ⪰ 0,
Σ_b tr P_b = Σ_b length(s_b)
```

with `g = f·∇w` for the w-bases in `ansatz.w` (list of blocks), forced-zero
bases `ansatz.s` (list of blocks), and V in span of `ansatz.V`. The bound is the
least feasible C (by bisection), reported as `T_min ≥ P.period_from_C(C)`.
`degree` is the V degree; `ansatz.degrees` has the repo's `(da, db, dc)`.

**Ansatz conventions.** Unless `ansatz.V` lists monomials explicitly, V ranges over all
monomials of degree 1..`degree` (time-average kinds; the constant is irrelevant) or
0..`degree` (`:barrier`). Putinar multipliers in the naive chain have the largest degree
with `deg(σ·g) ≤ maxdegree`, `maxdegree` = the residual degree rounded up to even.

## 5. Symmetries (metadata only)

`P.symmetries` is a Vector of generators
`(name, perm::Vector{Int}, sign::Vector{Int})` meaning the linear map
`x'_i = sign[i]·x[perm[i]]` (all `nvars`, time fixed). Each generator is an
exact symmetry of `dynamics`, `observable` and every set (checked in
`bench/test_problems.jl`). Continuous or non-signed-permutation symmetries are
described in `notes` only.

## 6. Problem list

| file | kind | size keywords | ansatz | direction | reference |
|---|---|---|---|---|---|
| `lorenz_mean.jl` | time average | `degree`, `observable ∈ (:z, :x2, :z2)` | V deg 2..8, global | upper | ⟨z⟩ ≤ 27 sharp (degree 2) |
| `lorenz96.jl` | time average | `n`, `degree`, `F=8`, `observable ∈ (:energy, :x1sq)` | V deg 2/4, global | upper | :energy: F²/2 = 32 sharp (equilibrium x=F) |
| `kolmogorov.jl` | time average | `kx, ky` (ky ≥ 4) | V deg 2, global | lower (dissipation) | 0.10345871 (1,4); 0.06705617 (4,4); 0.05916 (5,5) |
| `ks_galerkin.jl` | time average | `N`, `degree`, `ν=4/49` | V deg 2/4, global | upper (energy) | DNS estimate 10.7628 for N ≥ 8 |
| `barrier_time.jl` | barrier | `degree`, `T=2`, X0 disk | V(t,x) deg 2..20 on Ω×[0,T] | upper (max x) | sampled RK4 maximum |
| `lyapunov_sum.jl` | lyapunov | `system ∈ (:duffing, :lorenz)`, `k`, `degx`, `degz` | repo bases | upper | Duffing's orbit gives a floor of ≈0.88789738 for k=1,2,3. Lorenz has a sharp value of 11.82772345 for k=1 and a floor of 9.16105678 for k=2. Each full sum equals the divergence. |
| `lyapunov_hamiltonian.jl` | lyapunov | `k ∈ 1:3`, `degx`, `degz`, `E=3` | repo Hamiltonian bases (even z) | upper | validated axial-orbit floor 0.0774 and finite-time Benettin/QR estimates |
| `lorenz_chain.jl` | time average | `n` (units, 3n states), `degree`, `observable ∈ (:z1, :x1sq)`, `κ=1`, `vlocal` | V deg 2/4, global (`vlocal`: neighbouring units only) | upper | none (no symmetry; locally coupled control for term sparsity) |
| `period_lorenz.jl` | period | `degree` = d → (d, d, 2d) | repo bases | lower (period) | 1.5586522107161747 (AB orbit) |

`bench/test_problems.jl` checks every file: exact coefficients, quadratic/term forms agree,
declared conserved quantities are conserved exactly, declared symmetries are exact for
dynamics, observable and sets, plus problem-specific checks (L96 formula, KS against
collocation, compound matrices, scaled Lorenz, Van der Pol trajectories stay in Ω; for P8: H conserved
exactly, f = J∇H, Df Hamiltonian, A^[k] = k-th exterior power of Df via minors on random points,
time reversal reverses f and Φ, no signed permutation preserves H, redundancy of the ball, short Benettin run).
Kolmogorov was also checked against the FFT right-hand side in galerkin.jl (rel. error 7e-16).

## 7. Run entry points (bench harness)

- `examples/naive/<name>.jl` defines `run_naive(params::NamedTuple) -> row`.
- `examples/auxfn/<name>.jl` defines `run_aux(params::NamedTuple) -> row`.

`params` is exactly the keyword set for the problem constructor plus optional
method keys (`time_limit`, `threads`). Each script `include`s
`../problems/<name>.jl` itself. The harness runs each rung in a fresh
subprocess with the `bench/` environment active, after one warm-up call on the
smallest rung (to take JIT out of the timings). Ladders are listed in `bench/ladders.jl`;
run e.g. `julia --project=bench bench/run.jl lorenz96_d2 --method aux`.

`row` is a NamedTuple with the fields of the result record:

```
problem::String, method::String ("naive"/"aux"), params::String (e.g. "n=32,degree=2"),
n::Int, degree::Int, bound::Float64 (NaN if none), status::String,
build_s, solve_s, total_s, peak_gb::Float64 (harness fills peak_gb if NaN),
n_psd_blocks::Int, max_block::Int, n_rows::Int, notes::String
```

`n_rows` = number of scalar equality constraints passed to the solver
(coefficient-matching rows). `status` is the MOI termination status string;
the harness uses `TIME_LIMIT_WALL`, `MEMORY_LIMIT` and `ERROR` for its own
kills. `bound` is reported only when the primal-dual solution is feasible
(`OPTIMAL`, or `SLOW_PROGRESS`/`ALMOST_OPTIMAL` with feasible points, flagged
in notes); otherwise NaN.
