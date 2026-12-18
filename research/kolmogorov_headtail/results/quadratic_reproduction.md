# Quadratic joint head/tail Kolmogorov bounds: Julia reproduction of report 12

Code: `research/kolmogorov_headtail/KolmoQuadratic.jl`; tests: `test/test_kolmo_headtail.jl`.
Model: ν = 1/30, f = sin(4y)e_x, spatial averages (report 12 / `examples/problems/kolmogorov.jl`). H = 0 throughout, as in
report 12's `verify.py lower`.

## 1. Replay of report-12 proposals (`solutions.json`, decimals parsed as exact rationals)

`exact_lower` (port of `verify.py lower`) gives verify.py's integers ⌊10¹² L⌋ for **every** row K = 4, 6, 8, 12, 16, 24, 32
and all three modes. `upper_joint` / `gal_upper` (ports of the rational dual witnesses) reproduce the brackets
(width < 4·10⁻¹²; ⌈10¹² upper⌉ agrees with verify.py in every row). Whole table: ~10 s including compilation.

## 2. Independent pipeline: MOSEK search → exact rationals → exact verification

`search_joint` imposes all chain blocks (i = 1..K, residue 0..3), no active-set. MOSEK 4 threads, tolerances 1e-14.
Rationalisation: Float64 values taken exactly, negative slacks clipped, h and r raised to satisfy the strain cones
exactly, then `a` raised by the smallest δ found by bisection until every strict check passes; L is the exact Schur
value floored to 18 decimals and re-verified by `exact_lower`. The dual witness is then run on *our* proposal.

| K | mode | certified L (exact rational) | decimal | report 12 | our dual upper | width | search s | verify s | upper s | MOSEK status |
|---:|---|---|---|---|---|---:|---:|---:|---:|---|
| 4 | free | `67056171955662929/1000000000000000000` | 0.067056171955663 | 0.067056171956 | 0.067056171956410 | 7.5e-13 | 0.01 | 0.003 | 0.496 | SLOW_PROGRESS |
| 4 | sign | `25043365167023137/500000000000000000` | 0.050086730334046 | 0.050086730333 | 0.050086730334048 | 1.7e-15 | 0.00 | 0.005 | 0.000 | SLOW_PROGRESS |
| 4 | joint | `6257170848786541/125000000000000000` | 0.050057366790292 | 0.050057366789 | 0.050057366790366 | 7.4e-14 | 0.03 | 0.002 | 0.003 | SLOW_PROGRESS |
| 8 | free | `13258485730531147/250000000000000000` | 0.053033942922125 | 0.053033942921 | 0.053033942922162 | 3.7e-14 | 0.05 | 0.022 | 0.005 | SLOW_PROGRESS |
| 8 | sign | `50060078215161013/1000000000000000000` | 0.050060078215161 | 0.050060078215 | 0.050060078215626 | 4.7e-13 | 0.04 | 0.016 | 0.000 | SLOW_PROGRESS |
| 8 | joint | `3128755493099807/62500000000000000` | 0.050060087889597 | 0.050060087889 | 0.050060087891651 | 2.1e-12 | 0.06 | 0.020 | 0.004 | SLOW_PROGRESS |
| 12 | free | `10263760893251489/200000000000000000` | 0.051318804466257 | 0.051318804467 | 0.051318804468106 | 1.8e-12 | 0.08 | 0.148 | 0.006 | SLOW_PROGRESS |
| 12 | sign | `50060090217146397/1000000000000000000` | 0.050060090217146 | 0.050060090216 | 0.050060090217150 | 3.4e-15 | 0.03 | 0.112 | 0.000 | OPTIMAL |
| **12** | **joint** | `50060092731082843/1000000000000000000` | **0.050060092731083** | 0.050060092730 | 0.050060092731429 | 3.5e-13 | 0.26 | 0.133 | 0.011 | SLOW_PROGRESS |
| 16 | free | `50756157372123823/1000000000000000000` | 0.050756157372124 | 0.050756157371 | 0.050756157372125 | 9.9e-16 | 0.06 | 0.192 | 0.006 | OPTIMAL |
| 16 | sign | `12515022549574439/250000000000000000` | 0.050060090198298 | 0.050060090198 | 0.050060090198301 | 2.8e-15 | 0.07 | 0.208 | 0.001 | OPTIMAL |
| 16 | joint | `2002403641484631/40000000000000000` | 0.050060091037116 | 0.050060091036 | 0.050060091037245 | 1.3e-13 | 0.43 | 0.540 | 0.018 | SLOW_PROGRESS |

Search time = MOSEK solve after warm-up (model build excluded, < 1 s). Verify = rationalise + bisection on δ + exact check.
All rows are at or above report 12's certified values except K = 12 free (7·10⁻¹³ below; the δ bump costs that much).
K = 12 joint: certified **0.050060092731082843 ≥ 0.050060092730**, bracket [0.0500600927310828, 0.0500600927314290].
MOSEK's L agrees with solutions.json to ≤ 5.4·10⁻¹² in every row. "SLOW_PROGRESS" is MOSEK stalling at the
1e-14 tolerances; the solutions are still accurate to ~1e-12, and the exact check decides validity.

Regenerate: `reproduce([4, 8, 12, 16]; optimizer = …)` in `KolmoQuadratic`.

## 3. What the coefficient tests establish (test/test_kolmo_headtail.jl, ~35 s)

* Coordinate map: c_k = i a_k/λ_k (velocity on (k_y, −k_x), a_k vorticity of kolmogorov.jl); the real block Q acts as
  2Σ Q_lm (re_l re_m + im_l im_m)/(λ_lλ_m); ⟨sin(jy)e_x, u⟩ = −Re a_(0,j)/j; E = Σz²/λ, Z = Σz², Φ = ν‖∇u‖².
* Galerkin K = N ∈ {4, 6, 12}, free/sign, generic rational parameters: Φ − L − L_f V equals the assembled
  report-12 form monomial by monomial (chain blocks + shear block + constant). A sign flip of w₄ in the form breaks
  194 monomials (negative control).
* Joint, (K, N) ∈ {(4,8), (4,12), (6,10), (12,16)}: R + 2μ(Z−16E) equals the form with B(l) = νl(1+a+dl) + μ(l−16)
  and exact retained–omitted mixed entries; the only dropped entries are tail–tail shear couplings (same k_x, re–re /
  im–im only, |Δk_y| = j ∈ {4,12,…}), each with |M| ≤ j|w_j|/4 in unit coordinates (exact), so Gershgorin row sums
  ≤ C = ½Σj|w_j| (observed max ratio 0.96 at K=4, N=12). With slacks, R − form = p‖x‖² + (C+h+r)‖y‖² + T exactly.
* e, t ≠ 0 (K=4, N=8): the residual differs from the form only by cubic terms; none is purely retained (cubic in x
  cancels); both x²y and xy² occur. Sampled strain bound |cubic| ≤ (h*/√120)‖∇x‖(2‖x‖‖y‖+‖y‖²) holds (ratio ≤ 0.01;
  the radius √120 is report 07's absorbing ball, not checked here).
* No formula in report 12 was found to be wrong.
