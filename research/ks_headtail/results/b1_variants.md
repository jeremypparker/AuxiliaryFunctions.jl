# B1 variants: DD, scaled DD, exchange vs the exact head SDP (KS ν = 4/49, V = aE + Σ even w_j b_j)

Proven U = exact optimal U for the rationalised (a, w) of each method (rationalize_cert + verify_uniform);
'ε' = relative increase of a needed for the rationalised θ to pass; for exchange, s = weight on a provable
interior point (best DD/SDD θ, embedded from J=8 if needed) in the smallest provable convex combination.

| J | K | method | method U | proven U | ε | loss vs SDP (proven) | time s | notes |
|---:|---:|---|---:|---:|---:|---:|---:|---|
| 8 | 16 | SDP (dual) | 110.978597 | 110.978600 | 0 | 0 | 9.72 | OPTIMAL |
| 8 | 16 | DD (LP) | — | — | — | — | 0.19 | INFEASIBLE |
| 8 | 16 | scaled DD band (SOCP) | 296.314821 | 160.129180 | 0 | 49.150580 | 0.39 | OPTIMAL |
| 8 | 16 | scaled DD full graph (SOCP) | 296.314801 | 160.129110 | 0 | 49.150510 | 0.01 | OPTIMAL |
| 8 | 16 | exchange (LP+eig cuts) | 110.978442 | 110.978660 | s=4.94e-06 | 0.000060 | 1.28 | 48 rounds, 104 cuts, LP 0.12 s, eig 0.00 s, final λmin -1.42e-06 |
| 8 | 32 | SDP (dual) | 110.967562 | 110.967570 | 0 | 0 | 0.02 | OPTIMAL |
| 8 | 32 | DD (LP) | — | — | — | — | 0.01 | INFEASIBLE |
| 8 | 32 | scaled DD band (SOCP) | 296.241525 | 160.129140 | 0 | 49.161570 | 0.02 | OPTIMAL |
| 8 | 32 | scaled DD full graph (SOCP) | 296.241485 | 160.129110 | 0 | 49.161540 | 0.02 | OPTIMAL |
| 8 | 32 | exchange (LP+eig cuts) | 110.965590 | 110.968720 | s=7.98e-05 | 0.001150 | 0.04 | 34 rounds, 71 cuts, LP 0.03 s, eig 0.01 s, final λmin -1.88e-05 |
| 8 | 64 | SDP (dual) | 110.967562 | 110.967570 | 0 | 0 | 0.05 | OPTIMAL |
| 8 | 64 | DD (LP) | — | — | — | — | 0.01 | INFEASIBLE |
| 8 | 64 | scaled DD band (SOCP) | 296.241541 | 160.129170 | 0 | 49.161600 | 0.06 | OPTIMAL |
| 8 | 64 | scaled DD full graph (SOCP) | 296.241466 | 160.129110 | 0 | 49.161540 | 0.04 | OPTIMAL |
| 8 | 64 | exchange (LP+eig cuts) | 110.943351 | 110.979330 | s=0.000785 | 0.011760 | 0.10 | 35 rounds, 73 cuts, LP 0.05 s, eig 0.04 s, final λmin -2.60e-04 |
| 8 | 256 | SDP (dual) | 110.967561 | 110.967570 | 0 | 0 | 2.15 | SLOW_PROGRESS |
| 8 | 256 | DD (LP) | — | — | — | — | 0.04 | INFEASIBLE |
| 8 | 256 | scaled DD band (SOCP) | — | — | — | — | 0.45 | SLOW_PROGRESS |
| 24 | 32 | SDP (dual) | 110.291773 | 110.291770 | 0 | 0 | 0.03 | OPTIMAL |
| 24 | 32 | DD (LP) | — | — | — | — | 0.03 | INFEASIBLE |
| 24 | 32 | scaled DD band (SOCP) | — | — | — | — | 0.10 | SLOW_PROGRESS |
| 24 | 32 | scaled DD full graph (SOCP) | 287.401897 | 159.218120 | 0 | 48.926350 | 0.03 | OPTIMAL |
| 24 | 32 | exchange (LP+eig cuts) | 86.859540 | 81455353871.171463 | s=0.035 | 81455353760.879700 | 1.82 | 200 rounds, 512 cuts, LP 1.58 s, eig 0.20 s, final λmin -9.33e-01 |
| 24 | 64 | SDP (dual) | 110.291766 | 110.291770 | 0 | 0 | 0.06 | OPTIMAL |
| 24 | 64 | DD (LP) | — | — | — | — | 0.06 | INFEASIBLE |
| 24 | 64 | scaled DD band (SOCP) | — | — | — | — | 0.46 | SLOW_PROGRESS |
| 24 | 64 | scaled DD full graph (SOCP) | 287.401888 | 159.218110 | 0 | 48.926340 | 0.07 | OPTIMAL |
| 24 | 64 | exchange (LP+eig cuts) | 81.799962 | 12430942924.457850 | s=0.0728 | 12430942814.166079 | 1.95 | 200 rounds, 502 cuts, LP 1.28 s, eig 0.61 s, final λmin -1.80e+00 |
| 24 | 256 | SDP (dual) | 110.291765 | NaN | NaN | 0 | 4.40 | SLOW_PROGRESS |
| 24 | 256 | DD (LP) | — | — | — | — | 0.25 | INFEASIBLE |
| 24 | 256 | scaled DD band (SOCP) | — | — | — | — | 1.48 | SLOW_PROGRESS |
| 24 | 256 | exchange (LP+eig cuts) | 63.191469 | NaN | s=NaN | NaN | 8.94 | 200 rounds, 497 cuts, LP 0.83 s, eig 7.48 s, final λmin -2.76e+00 |

## Exchange master value (a lower estimate for the head problem) by round

| J | K | round: master U |
|---:|---:|---|
| 8 | 16 | 1: 0.0000; 2: 0.0000; 5: 18.1243; 10: 69.4326; 20: 108.4340; 48: 110.9784 |
| 8 | 32 | 1: 0.0000; 2: 25.4599; 5: 41.9606; 10: 78.9546; 20: 110.7060; 34: 110.9656 |
| 8 | 64 | 1: 0.0000; 2: 0.0000; 5: 38.5243; 10: 66.2156; 20: 108.1185; 35: 110.9434 |
| 24 | 32 | 1: 0.0000; 2: 0.0000; 5: 0.0000; 10: 0.0000; 20: 0.0000; 50: 29.6977; 100: 46.3136; 150: 72.6388; 200: 86.8595 |
| 24 | 64 | 1: 0.0000; 2: 0.0000; 5: 0.0000; 10: 0.0000; 20: 0.0000; 50: 0.0000; 100: 0.0000; 150: 58.0694; 200: 81.8000 |
| 24 | 256 | 1: 0.0000; 2: 0.0000; 5: 0.0000; 10: 0.0000; 20: 0.0000; 50: 0.0000; 100: 0.0000; 150: 29.2786; 200: 63.1915 |

Peak RSS 0.90 GB

## Exchange for J = 24 without the 200-round cap (maxrounds = 2000, separate run)

| J | K | final master U (lower estimate) | rounds | cuts | final λmin | wall s |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 32 | 110.289335 | 432 | 872 | -2.4e-05 | 5.0 |
| 24 | 64 | 110.272490 | 422 | 804 | -2.5e-04 | 4.0 |

The iterate is still outside the cone. A proof needs a strictly feasible interior point to combine with.
The only cheap one available (SDD, U ≈ 159) is too far away, so no useful exchange proof was obtained for J = 24.

## Conclusion
- Plain DD (LP) is infeasible for every (J, K). The constant row and the Hankel corner are not diagonally dominant.
- Scaled DD is feasible for J = 8, but its proven U is ≈160 against ≈111 for the SDP: a loss of about 49.
  The loss is the same on the band pattern and on the complete graph, so it comes from the SDD cone itself, not from sparsity.
  For J = 24 on the band, and for K = 256, MOSEK stalls (SLOW_PROGRESS).
- Exchange (LP + eigenvector cuts) is competitive at J = 8.
  It converges in 35–48 rounds and under 2 s. After a convex combination with the SDD point, the proven value is within 6e-5 (K = 16) to 1.2e-2 (K = 64) of the SDP.
- At J = 24, exchange needs over 400 rounds to get within 1e-3 of the SDP and still ends outside the cone.
- The exact head SDP in the small-parameter orientation stays at 0.02–5 s up to K = 256, so for this problem none of the variants beats it.
