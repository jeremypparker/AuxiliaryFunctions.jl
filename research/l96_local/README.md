# 30. Lorenz-96: local certificates, spatial fluxes, and where locality stops

Opus agent • 18 December 2026 • worktree `AuxiliaryFunctions.jl-wt/l96local`, branch `l96local` (based on `scale`)

This report tests review 28 §B3: replace one global SDP by a bounded **window** certificate whose fluxes telescope around the ring. The proof data are then O(1) for every n.

**Verdict.**
- **Locality works for the spatially averaged observable in the quadratic class.** The bound on mean (x_i − x_{i−1})² is 45.213307. It comes from one window of four sites with a 5×5 Gram, is replayed in exact rationals, and is valid for **every** n ≥ 4. It equals the n → ∞ limit of the full quadratic SDP, which approaches it from below: 45.028 at n=16, 45.2128 at n=512. A window of one site is already optimal.
- **For the defect x_1², locality reproduces the full quadratic SDP.** A translation-invariant bulk plus one exceptional head is within 0.04–0.5% of the full SDP at n = 16…128 and runs unchanged to n = 10⁵. The two Gram blocks are 9 and 24, and a solve takes 0.4 s. **But U/n does not improve with window size.** U/n tends to ≈12.7, so the bound stays extensive. That is the negative result about locality the review asked for.
- **Degree 4 (quartic V) is where locality fails.** At finite n the full quartic SDP beats the quadratic SDP by 0.1–2.8 for diffsq and by 30% for x_1² at n=16. None of these is reproduced locally. I tried local cubic and quartic densities on windows up to 5 sites, an energy sensor g(E/n), mean-field correlation sensors, and sensor-dependent fluxes. Every quartic local or mean-field certificate returns the quadratic value. The gain therefore comes from long-range (Fourier-local) structure, not from a bounded stencil.

Code: `research/l96_local/` (`LocalSOS.jl`, `models.jl`, `ring.jl`, drivers `run_*.jl`, `full_sdp.jl`, results in `results/`). Tests: `test/test_l96_local.jl`, 32 tests, registered in `test/runtests.jl` under the e2e block because they need Mosek. The only change outside `research/` and `test/` is a `:diffsq` observable added to `examples/problems/lorenz96.jl`, with the cyclic shift declared. Nothing under `src/` was touched.

## 0. Machinery

`LocalSOS.jl` is a small, self-contained exact toolkit. It deliberately does not use the package IR, because the whole point is that nothing of size n is ever built.
- **Lattice polynomials** are labelled by site k ∈ ℤ, plus auxiliary scalar labels for global sensors. The exact lattice Lie derivative is ẏ_k = β(y_{k+1} − y_{k−2})y_{k−1} − y_k + γ. All runs use y = x/F (β = F, γ = 1) and multiply bounds by F². Without this scaling, cubic and quartic runs gave spurious values such as 7452 at n=1024. The exact replay rejected those values. After scaling they disappeared.
- **Affine SOS problems.** The pipeline runs in this order:
  1. Every row outside the Gram span, which covers the odd top degree and quintic cancellation, is eliminated **exactly before the SDP** by sparse rational elimination. These equations are solved jointly with v and j, as the review requested.
  2. A sound facial reduction is iterated to a fixed point. A zero row fed only by same-sign diagonal entries removes those basis elements; this works for any block, including localisers.
  3. Phase 1 minimises U.
  4. Phase 2 maximises the minimal Gram eigenvalue at an adaptively backed-off U.
- **Exact replay.** Free decision values are rounded to 2⁻⁴⁰ and pivots are recomputed exactly, so the cancellations hold exactly. Rows reachable only through a single-term localiser are fixed on that block. The σ₀ Gram is projected exactly onto the affine row constraints, and every block is then tested by exact rational LDLᵀ. The "certified" column is this exactly replayed bound. Rows marked "numerical only" have no exact replay; these are the cubic and quartic local problems, whose PSD faces are structural.
- **Ring replay** (`ring.jl`) is independent of the lattice code. It uses the problem-format Lie derivative of `examples/problems/common.jl`. A test also checks that Lie against the package's own compiled `QuadKernel` (`src/core/dynamics.jl`).

**Theorem (aliasing).** Let r be a polynomial in window variables with r = U − φ − L_f v + j − S j as lattice polynomials. Let π_n(k) = k mod n. Then for every n ≥ 4,

  Σ_{i∈ℤ_n} (S^i r)∘π_n = n·(U − Φ_n − L_{f_n} V_n),  where V_n = Σ_i (S^i v)∘π_n.

Proof: for every lattice polynomial p, L_{f_n}(p∘π_n) = (L_f p)∘π_n. This follows from the chain rule, because the ring vector field is the lattice formula with aliased indices. The flux sum telescopes on ℤ_n, and substitution preserves SOS. So **one** exact window certificate is a theorem for all n ≥ 4, with no "sufficiently long" condition: windows longer than n simply alias. The defect certificates use n − |H| bulk windows, so they need n ≥ |H|, the head length (16 for the largest head).

## 1. Explicit-completion baseline and head SOS (Φ = x_1²)

**Baseline (v = 0).** V = a·E. The analytic optimum is F²(√n+1)²/4 at a = 1 + 1/√n. Three independent computations agree:

| n | formula | head SDP (exact replay) | package SDP, V ∈ Span{E} (`full_sdp.jl … energy`) | a at optimum |
|---:|---:|---:|---:|---:|
| 16 | 400.00000 | 400.00000 (cert 400.00040) | 399.99999999755 | 1.25000 |
| 32 | 709.01934 | 709.01933 | 709.01933607 | 1.17678 |
| 128 | 2426.03867 | 2426.03865 | 2426.03866588 | 1.08839 |

**Coefficient check.** At n=16 the exact ring residual U − x_1² − L_f(aE + v) equals the head residual plus Σ_ext a(x_i − F/2)². This holds coefficient by coefficient for random rational (a, v) on 1, 3 and 5 sites, with both the problem-format Lie and the package `QuadKernel` (test "defect head").

**Head SOS.** V = aE + v(x_W). n enters through one objective coefficient, (n − |I|)F²/4 on a. All values below are certified by exact replay.

| v | n=16 | n=64 | n=1024 | n=100 000 | U/n at 10⁵ |
|---|---:|---:|---:|---:|---:|
| 0 (formula) | 400.00 | 1296.00 | 17424.0 | 1 610 135.3 | 16.101 |
| linear, 1 site | 395.389 | 1279.47 | 17309.04 | 1 608 576.6 | 16.086 |
| linear, 3 sites | 374.687 | 1272.71 | 17276.50 | 1 608 381.9 | 16.084 |
| linear, 5 sites | 345.947 | 1220.19 | 17214.30 | 1 608 320.3 | 16.083 |
| cubic, 1/3/5 sites | identical to linear | | | | |

- **Cubic v collapses exactly to linear v.** The quartic top −∇v₃·B has no y_i⁴ terms. Facial reduction therefore removes every y_i², and then every y_iy_j at distance ≥ 3. The elimination then forces v₃ = 0 and the quadratic part of v to 0. This is a structural fact, not a solver accident: free variables after elimination are 3, 5 and 7.
- **Loss against the full n=16 quartic (223.83):** +54.6% for the best head (345.95). Against the full quadratic (316.24) it is +9.4%.
- **U/n → F²/4 = 16.** Head positivity forces a ≥ 1 (the diagonal of y_1²), and energy-only exterior sites cost aF²/4 each.

## 2. Spatial flux certificates for spatially averaged observables

Window residual r = U − φ − L_f v + j − S j. Here v has degree ≤ d on sites 0..w−1, j has degree ≤ d+1 on sites −2..w−1, and r lives on sites −2..w. Quintic and odd-top rows are eliminated jointly with v and j before positivity is imposed.

| observable | window / degree | free after exact elimination | Gram | bound | certified |
|---|---|---:|---:|---:|---:|
| mean energy (sanity) | w=1, quad | 12 | 5 | 32.000000 | 32.000063 (sharp, the equilibrium attains it) |
| mean energy | w=3, cubic | 145 | 28 | 32.000000 | numerical only |
| mean (x_i−x_{i−1})² | w = 1,2,…,8, quad | 12 … 103 | 5 … 12 | **45.213244** for every w | **45.213307** (all w) |
| ″ | w = 1…5, cubic v / quartic r | 38 … 385 | 15 … 45 | 45.213244 | numerical only |
| ″ | w = 1…3, quartic v (quintic cancelled jointly) | 38 … 150 | 15 … 28 | 45.213244 | numerical only |
| ″ + energy sensor n·g(E/n), g deg 2–3 | w = 1, 3 | 24 … 40 | 9–13 (+3+3) | 45.213245 | 45.213309 |
| ″ + mean-field sensors (ε, μ, C₁…C₃), h deg ≤ 4, sensor-dependent flux | w ≤ 3 | ≤ 534 | ≤ 49 (+8×9) | 45.213243 | numerical only |

**Full SDP (package, cyclic symmetry) for comparison.** Every full value lies below the local bound, as it must, because the local certificate is feasible for every n.

| n | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 | 32 | 36 | 40 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| quadratic | 42.002 | 44.393 | 44.083 | 44.260 | 45.028 | 44.652 | 44.795 | 45.207 | 44.875 | 45.007 | 45.110 | 44.993 | 45.114 | 45.066 | 45.108 | 45.171 | 45.203 | 45.210 | 45.2128 |
| quartic | 39.241 | 43.262 | 41.364 | 42.135 | 44.894 | 42.590 | 43.576 | 44.598 | 43.286 | 44.472 | 44.069 | 43.800 | 44.894 | 44.285 | 44.061 | — | — | — | — |

Quartic n=48 was killed at 8.3 GB during the build. Full SDP cost: quadratic 4.5 s at n=512; quartic 21 s and 3.0 GB at n=40.

**Ring replay of the w=1 certificate** (U = 45.21330748…):

| n | method | result | time |
|---:|---|---|---:|
| 16, 64, 256, 1024, 4096 | exact coefficient identity, problem-format Lie | holds | 0.9 s at 4096 |
| 100 000 | exact coefficient identity | holds | 312 s |
| 10⁴, 10⁵ | exact rational evaluation at 2 random integer points (Schwartz–Zippel, labelled probabilistic) | defect 0 | 9 s at 10⁵ |

**Interpretation.**
- **The bound does not depend on w for w ≥ 1 in the quadratic class.** It equals the infinite-lattice quadratic value. This is Fejér–Riesz: a non-negative trigonometric symbol of bandwidth b is |h|² with h of bandwidth b, so a single window square plus a flux represents it exactly.
- **Cost against n:** one 5×5 SDP (10 ms) for all n. The full SDP needs n-dependent work and only ever approaches the local value from below.
- **Degree does not help locally.** Every cubic/quartic local, energy-sensor and mean-field variant returns 45.21324. The full quartic SDP is 0.13–2.8 lower at every tested n ≤ 40, and its maximum over those n is 44.894 (n = 16, 32). At n=22 the quadratic is already 45.207, essentially the supremum, while the quartic is 44.598.
- **Where the quartic gain comes from.** Inspecting the n=16 quartic V (`inspect_full_V.jl`) shows V₄ ∝ E², the only quintic-cancelling quartic. It also shows cubic and quadratic parts that do **not** decay with distance: x₁²x_k and x₁x_k coefficients are of comparable size for all k. The gain is long-range or Fourier-local, through powers at the resonant wavenumbers. A bounded stencil plus short-range mean-field sensors cannot express that.
- **Open question.** Does the finite-n quartic gain survive as n → ∞? The evidence (n=22 versus 32) suggests it does, by about 0.3–0.6. If so, the infinite-lattice quartic bound is below 45.21 and **local certificates are not asymptotically sharp beyond quadratic degree**.

## 3. Defect with a translation-invariant bulk and an exceptional head, and the locality failure

V = Σ_i S^i v_b + v_h. Each bulk window carries r_b = c − L_f v_b + j − S j, one SOS. The head residual is
R_h = U_h − x_0² − Σ_{i∈H} S^i L_f v_b − L_f v_h + S^{h0} j − S^{h1+1} j.
The total is U = U_h + c(n − |H|), so n appears only in the objective. A test checks the identity "ring residual = Σ_{i∉H} S^i r_b + R_h" exactly at n = 16 and 17. For the w=5 certificate, `run_replay.jl` checks it with exact rational coefficients at n = 16, 1024 and **100 000**. The last takes 571 s with the dictionary-based problem-format Lie, and the window Grams pass exact LDLᵀ.

| n | energy bulk + 5-site head | quad bulk w=1 | quad bulk w=3 | quad bulk w=5 | full quadratic SDP | full quartic SDP |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 345.947 | 333.808 | 320.620 | **316.354** | 316.239 | 223.830 |
| 32 | 645.874 | 588.230 | 563.637 | **553.266** | 550.422 | MEMORY (n ≥ 24) |
| 64 | 1220.20 | 1053.72 | 1020.86 | **1010.35** | 1007.99 | — |
| 128 | 2332.07 | 1942.69 | 1906.68 | **1898.19** | 1896.44 (14.3 s, 2.3 GB) | — |
| 1024 | 17214.5 | 13775.6 | 13722.0 | **13714.3** | n=256: MEMORY | — |
| 100 000 | 1 608 330 | 1 272 102 | 1 271 713 | **1 271 640** | — | — |
| U/n at 10⁵ | 16.08 | 12.721 | 12.717 | 12.716 | | |
| bulk cost c per site at 10⁵ | 16.04 | 12.681 | 12.680 | 12.679 | | |

All bounds in the table are certified by exact replay. Cost is constant in n: Gram blocks 5+12 to 9+24, solve 0.04–0.7 s. The full quadratic SDP needs 14 s and 2.3 GB at n=128 and runs out of memory at 256.

**Negative result about locality (as the review asked).**
- U/n does **not** improve with window enlargement. The bulk cost is 12.681 at w=1, 12.680 at w=3 and 12.679 at w=5. U/n tends to ≈ 12.7, so the defect bound is extensive.
- Analytically, the head forces a total energy coefficient a ≥ 1. The best bulk with energy plus uniform linear part gives c = (F + 8/9)²/4 − 8F/9 = 12.642 at a = 1, where the symbol min of cos 2θ − cos θ is −9/8. The numerical bulks sit at this value up to head/n corrections.
- Every local defect certificate in the quadratic class is therefore ≥ ≈12.64·n.

**Quartic attempts for the defect.**
- I used a global energy sensor ε = E/n with V = n·g(ε) + bulk + head, shared multipliers for Σ(y_i² − 2ε) = 0 and Σ(y_i − μ) = 0, and localisers 2ε − μ² ≥ 0 and ε ≥ 0.
- This is identical to the quadratic results at n ≥ 16: 333.81 at n=16 and 13775.6 at n=1024.
- Adding the n-dependent head cap 2nε ≥ |y_head|² helps only when the head covers the whole ring. At n=8 it gives 144.63 (linear head) and 133.27 (quadratic head), against the full quartic 127.73 and the full quadratic 174.68.
- At n=16 the cap gives nothing (333.84). At n=64 a quadratic head gives 1043.28 (certified) against 1053.72 without it.
- At n=1024 the gain is 13766.55 against 13775.49 in floating point. The certified value with the cap, 13780.27, is *worse* than the uncapped 13775.63, because the margin backoff needed by the larger, near-degenerate head exceeds the gain. The gain fades as the cap weakens like 1/n.
- At n=10⁵ the uncapped sensor model gives 1 272 183 (U/n 12.72), the same slope as the quadratic bulk. The remaining capped rows at 10⁵ are in `results/defect_sensor.md`.
- In short, the 30% quartic gain of the full SDP at n=16 is global. It is not a bounded-window effect.

## 4. What this means for the programme

1. **For spatially averaged observables, build window certificates first.** They give exact, n-independent theorems in milliseconds, and in the quadratic class they are provably as good as the n → ∞ full SDP (Fejér–Riesz). The quadratic "full SDP ladder" in n is unnecessary for such observables.
2. **For defects, bulk + head is the right reduction at fixed degree.** It matches the full quadratic SDP to 0.1% with O(1) data. But the bound is extensive with slope ≈ 12.64, and more locality cannot change the slope.
3. **Beyond quadratic degree, locality is the wrong unit.** Every quartic improvement seen in the full SDPs uses non-decaying or Fourier-resonant structure; the n=16 quartic V has non-decaying cubic and quadratic coefficients. The next test should be a **Fourier sensor** rather than a bigger window: V = n·h(P_θ₁, …, P_θ_m, ε, μ) with mode powers P_θ at a few resonant wavenumbers. Its Lie derivative is a sum of triad terms, which can be closed with a bounded number of resonant triads plus a provable exterior estimate, as in review §B1 for spectral heads.
4. **Engineering lessons.**
   - Variable scaling (y = x/F) was essential for every cubic or quartic local problem.
   - Exact elimination plus facial reduction made all quadratic certificates replay exactly.
   - Local cubic and quartic problems sit on structural faces where the sharp optimum touches. Exact replay there needs a face-aware basis, so those rows are reported as numerical.

## Files

- `research/l96_local/LocalSOS.jl` — exact polynomials, lattice Lie, affine SOS, elimination, facial reduction, two-phase Mosek solve, exact rational replay, `solve_certified`.
- `research/l96_local/models.jl` — `defect_head`, `defect_bulk_head`, `defect_sensor` (+cap), `flux_cert`, `flux_sensor_cert`, `flux_mf_cert`.
- `research/l96_local/ring.jl` — aliasing to rings, problem-format and package-kernel Lie, exact ring replays, random-point exact replay.
- `research/l96_local/run_defect.jl`, `run_flux.jl`, `run_replay.jl`, `full_sdp.jl`, `inspect_full_V.jl`; results in `research/l96_local/results/` (`defect_head_bulk.md`, `defect_sensor.md`, `flux.md`, `replay_large.md`, `full_*.log`).
- `test/test_l96_local.jl` — 32 tests: lattice Lie against ring Lie, head identity at n=16 against both Lie implementations, baseline formula at 16/32/128 with exact replay, bulk/head and sensor ring identities, flux identities at n = 8, 16, 17 and 40 (random-point), mean-energy 32 with exact replay.
