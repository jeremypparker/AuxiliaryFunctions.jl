# 33. Lorenz-96 Fourier heads for quartic auxiliary functions

F = 8. The Fourier head recovers part of the finite-ring gain for the mean squared difference. The fraction depends strongly on which frequencies reach the head. Five pairs ranked by instability recover about 9%, 63%, and 0% at n = 16, 24, and 32. Nearly full recovery in the tested ranking needs most of the spectrum. For any head with a fixed number of Fourier modes, a single-wave construction rules out a uniform improvement over the limiting quadratic bound within this dictionary.

## Finite rings

The observable is Φ = n⁻¹ Σᵢ(xᵢ − xᵢ₋₁)². The full SDP columns are numerical reference values from report 30. Head sizes count the mean and both members of each pair. If selected, the Nyquist mode contributes one. Percentages use the numerical quadratic-to-quartic gap at each n.

| n | Full quadratic | Full quartic | Pairs by instability | Head size | Head SDP estimate | Gain recovered | Exact upper bound |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 45.028194 | 44.894136 | 5 | 11 | 45.016495 | 9% | 45.018 |
| 16 | | | 6 | 13 | 44.925618 | 77% | 44.927 |
| 16 | | | 8 | 16 | 44.894167 | >99% | 44.900 |
| 24 | 44.875008 | 43.285997 | 5 | 11 | 43.874712 | 63% | 43.877 |
| 24 | | | 8 | 17 | 43.514065 | 86% | 43.517 |
| 24 | | | 12 | 24 | 43.286220 | >99% | 43.295 |
| 32 | 45.114208 | 44.894476 | 5 | 11 | 45.114209 | ≈0% | |
| 32 | | | 8 | 17 | 45.017864 | 44% | 45.021 |
| 32 | | | 16 | 32 | 44.895192 | >99% | 44.906 |

A second selection used a band of radius two around the critical quadratic wavenumber and its second harmonic, closed under conjugation. It improves on the same-order instability heads at n = 24 and 32. At n = 24, the central frequencies coincide up to conjugation.

| n | Critical k | Head size | Head SDP estimate | Gain recovered | Exact upper bound |
|---:|---:|---:|---:|---:|---:|
| 16 | 5 | 12 | 44.988454 | 30% | 44.991 |
| 24 | 8 | 11 | 43.702525 | 74% | 43.706 |
| 32 | 10 | 15 | 44.998182 | 53% | 45.002 |

The mean-only head already matches the numerical quadratic SDP at all three sizes. At n = 64, 128, and 256 the five-pair instability heads also matched the mean-only values to about 6×10⁻⁶. Those larger runs were numerical.

## Dictionary and cost

Set y = x/8 and zₖ = n⁻¹ Σⱼ yⱼ exp(−2πikj/n). The lifted variable is E = ½ Σₖ |zₖ|² and its derivative is z₀ − 2E. The auxiliary function is aE + bE² + E ℓ(z_H) + P(z_H), with P of degree at most three. For the mean squared difference, the auxiliary dictionary contains only monomials of total wavenumber zero. In particular, ℓ only uses z₀. The head is closed under conjugation, includes z₀, and ranks pairs by −1 + 8[cos θ − cos(2θ)] at the equilibrium y = 1.

The lifted residual has degree at most two in the exterior modes. The equality multiplier for Σₖ |zₖ|² − 2E has weighted degree two in the head and E, with weight two for E. The SOS basis is 1, E, all zₖ, and zᵢzⱼ with at least one head index. A second SOS over 1 and all zₖ multiplies E. Momentum separates the Grams into small Hermitian blocks with conjugate sectors paired. The defect solve uses one Hermitian block per SOS.

For a fixed head size H, the mean-difference SDP has O(n) blocks of order O(H), O(nH) total Gram order, and O(nH²) coefficient rows or fewer. With an all-mode head this advantage in total size diminishes, but momentum still gives small blocks at the sizes tested. Timings below are MOSEK solve times after warm-up. Peak RSS is cumulative within each scan process. The Gram order shown is Hermitian before the solver's real embedding.

| n | Five-pair max / sum Gram order | Five-pair solve | All-mode solve | Prior full quartic solve / peak |
|---:|---:|---:|---:|---:|
| 16 | 10 / 89 | 0.06 s | 0.05 s | 0.23 s / 1.00 GB |
| 24 | 11 / 141 | 0.12 s | 0.29 s | 1.59 s / 1.05 GB |
| 32 | 12 / 193 | 0.14 s | 0.98 s | 6.98 s / 1.42 GB |
| 64 | 12 / 402 | 0.55 s | — | — |
| 128 | 12 / 818 | 1.30 s | — | — |
| 256 | 12 / 1650 | 3.97 s | — | — |

Peak RSS was 0.84 GB for the n ≤ 32 scan and 0.94 GB for the larger fixed-head scan. The prior timings are historical comparisons.

## Uniform obstruction and exact quadratic bound

Write c = cos θ, d = cos θ − cos(2θ) = (1−c)(1+2c), and take a state supported on the mean m and the conjugate pair ±k. Let s be the sum of the two mode powers. Select k so that 0, ±k and ±2k are distinct and the head misses ±k and ±2k. The Fourier equations give

- ż₀ = 1 − m − 8ds.
- Ė = m − m² − s.
- żₖ = [−1 + 8m(exp(iθ) − exp(−2iθ))] zₖ.

If 0 < m = 1/(8d) < 1 and s = m(1−m), all head derivatives and Ė vanish. The derivative of every diagonal quadratic mode power vanishes as well. The only potentially nonzero vector-field components besides ±k are at ±2k. Hence any pointwise auxiliary-function certificate in the tested dictionary, even with extra diagonal quadratics, must have

    U ≥ W(c) = 128(1−c) m(1−m).

These states serve as pointwise tests of the certificate. Their use requires no assertion about a long-time trajectory. For a head of bounded cardinality, the number of forbidden wavenumbers is bounded uniformly in n. One can therefore find admissible k with 2πk/n arbitrarily close to any prescribed interior angle, even if the head and coefficients change with n.

For a chosen tangency point c, define b = −1/[4(1−4c)] and a = 2(1−c) − 8bd. The quadratic auxiliary function aE + bz₀ has mean centre m₀ = (a−b)/(2a) and upper bound Q(c) = 16(a+b)²/a in x units. Its exterior symbol at cos θ = t is

    a + 8b(1−t)(1+2t) − 2(1−t) = −16b(t−c)².

Thus Q(c) is valid uniformly whenever a > 0 and b < 0. Its difference from the witness is exactly Q(c)−W(c) = 64a(m−m₀)². At the rational endpoints −414295/10⁶ and −414294/10⁶ the signs of m−m₀ are respectively positive and negative, with 0 < m < 1, a > 0, and b < 0 throughout. At a crossing c* the witness and the quadratic upper bound coincide. The fixed-cardinality head class therefore has the same best uniform bound as the quadratic class, approximately 45.213244046. This obstruction leaves open uniform gains from dictionaries whose size grows with n or whose variables aggregate bands of frequencies.

The exact rational checks use c = −4142947/10⁷ and give W(c) > 45.21324404 and Q(c) < 45.21324405. In particular, **45.21324405 = 904264881/20000000** is a verified quadratic upper bound for every n ≥ 4. For a rational site-space form, apply (S + S⁻¹)/2 − cI to y − z₀ and multiply its mean square by −16b. Add a(z₀−m₀)² and the nonnegative constant (45.21324405−Q(c))/64. This gives the exact residual for that bound.

## Defect observable x₁²

With symmetry removed, Φ/64 = (Σₖ zₖ)² directly couples the local site to the mode amplitudes. The dictionary additionally allows linear terms on all modes. At n = 16 the estimates were 316.209 with just the mean in the nonlinear head, 297.571 with two pairs, 279.001 with four pairs, and 247.964 with six pairs. The six-pair result recovers about 74% of the historical gap from 316.239 to 223.830. The **exact upper bound is 249**. The largest Hermitian Gram has order 148. The margin solve took 14 s and the exact replay took 15 s, with peak RSS 1.32 GB. The defect experiment covers n = 16.

## Verification and reproduction

The replay encloses the roots of unity by rationals, rounds the SDP output to rational centres, and restores the Gram identity coefficient by coefficient at those centres. Each chosen Gram entry serves one coefficient row up to conjugation. The root enclosure bounds the remaining exact coefficient corrections, and the rational PSD check budgets their maximum row sum. Small blocks use exact LDLᵀ. Larger blocks use an approximate Cholesky to propose factors, followed by exact rational residual and inverse-norm inequalities. MOSEK is used for the search and provides no premise of the replay. Numerical estimates in the tables are solver outputs. Only the entries in the exact upper-bound columns are certified at the displayed decimal.

The exact finite replay uses root enclosures for n of the form 2^j or 3×2^j. The local tests check the Fourier field, lifted energy, observables, and the rational uniform residual against the site equations. Run these commands from the worktree using the test environment.

```powershell
julia --project=test test/test_l96_local.jl
julia --project=test research/l96_local/run_fourier.jl 16,24,32 0,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16
julia --project=test research/l96_local/run_fourier.jl 64,128,256 0,5
julia --project=test research/l96_local/run_fourier.jl harmonics
julia --project=test research/l96_local/run_fourier.jl verify
julia --project=test research/l96_local/run_fourier.jl 16 0,2,4,6 defect
julia --project=test research/l96_local/run_fourier.jl verify-defect
```

The window wrap-up is commit eb2d710. It keeps the include guard fix and records the pending sensor runs. The capped n = 100000 iterates failed exact replay.
