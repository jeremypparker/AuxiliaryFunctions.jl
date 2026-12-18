# KS quadratic head/tail scan (ν = 4/49)

## Replay of the review's B10 certificate (Julia, exact)

B10: ok=true  s=9.9371576485  min pivot=0.108  replay 0.387 s

## Finite truncations with no tail (family aE + Σ even w_j b_j, N = K = J): matches full SDP?

| N | U (dictionary, Float) | full SDP (SUMMARY) |
|---:|---:|---:|
| 8 | 107.400250 | 107.40025 |
| 16 | 110.291745 | 110.29175 |
| 32 | 110.291766 | 110.29177 |

## Uniform certificates (all odd N ≥ J and the PDE form limit)

| J | K | search status | search U (Float) | exact min U for rounded θ | certified U | verify | search s | verify s |
|---:|---:|---|---:|---:|---:|---|---:|---:|
| 4 | 16 | DUAL_INFEASIBLE | 6.632963 | — | — | fail | 0.01 | 2.04 |
| 8 | 16 | OPTIMAL | 110.9785971 | 110.9785968 | 554893//5000 | true | 0.01 | 0.10 |
| 8 | 32 | OPTIMAL | 110.9675619 | 110.9675616 | 11096757//100000 | true | 0.02 | 0.01 |
| 12 | 24 | OPTIMAL | 110.2950356 | 110.2950351 | 344672//3125 | true | 0.02 | 0.01 |
| 12 | 32 | OPTIMAL | 110.2950351 | 110.2950340 | 344672//3125 | true | 0.02 | 0.01 |
| 16 | 32 | OPTIMAL | 110.2917789 | 110.2917782 | 5514589//50000 | true | 0.01 | 0.02 |
| 16 | 48 | OPTIMAL | 110.2917771 | 110.2917770 | 5514589//50000 | true | 0.03 | 0.07 |
| 24 | 48 | OPTIMAL | 110.2917656 | 110.2917655 | 11029177//100000 | true | 0.04 | 0.14 |
| 24 | 64 | OPTIMAL | 110.2917659 | 110.2917657 | 11029177//100000 | true | 0.05 | 0.23 |
| 24 | 128 | OPTIMAL | 110.2917657 | 110.2917656 | 11029177//100000 | true | 0.17 | 1.43 |
| 24 | 256 | SLOW_PROGRESS | 110.2917656 | 110.2917655 | 11029177//100000 | true | 2.29 | 9.76 |
| 32 | 64 | OPTIMAL | 110.2917657 | 110.2917656 | 11029177//100000 | true | 0.07 | 0.33 |
| 32 | 96 | OPTIMAL | 110.2917659 | 110.2917656 | 11029177//100000 | true | 0.12 | 1.15 |

## Orientation: same head SDP, dual (p equality rows) vs JuMP LMI (n(n+1)/2 rows)

(primal capped at K = 128: an earlier run at K = 256 took 746 s and pushed this process to 16.5 GB RSS)

| J | K | dual s | primal s | dual U | primal U | process peak RSS GB after |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 64 | 0.05 | 2.02 | 110.2917659 | 110.2918441 | 0.88 |
| 24 | 128 | 0.19 | 40.08 | 110.2917657 | 110.4089526 | 2.52 |

## Cost against N for the best certificate (U = 11029177//100000, J = 24, K = 48)

The exact proof is the same object for every N ≥ J: its replay time is independent of N.
Column 'banded Float check' is an optional non-rigorous O(N·J²) LDL of the actual N-mode matrix.

| N | exact proof replay s | proof alloc MB | banded Float check s | min pivot | Schur U needed | full SDP (SUMMARY) |
|---:|---:|---:|---:|---:|---:|---|
| 32 | 0.020 | 4.8 | 0.000 | 0.216 | 110.2917655 | 110.29177, 2.0 s, 0.97 GB |
| 64 | 0.032 | 4.8 | 0.000 | 0.216 | 110.2917655 | 110.29178, 0.6 s, 0.97 GB |
| 128 | 0.033 | 4.8 | 0.000 | 0.216 | 110.2917655 | 110.29177, 10.9 s, 1.73 GB |
| 256 | 0.022 | 4.8 | 0.000 | 0.216 | 110.2917655 | MEMORY_LIMIT (7.7 GB) |
| 512 | 0.030 | 4.8 | 0.000 | 0.216 | 110.2917655 | MEMORY_LIMIT (7.9 GB) |
| 1024 | 0.032 | 4.8 | 0.001 | 0.216 | 110.2917655 |  |
| 10000 | 0.031 | 4.8 | 0.006 | 0.216 | 110.2917655 |  |
| 100000 | 0.035 | 4.8 | 0.082 | 0.216 | 110.2917655 |  |

Peak RSS of this process: 2.53 GB

Best certificate coefficients (exact rationals):
a = 1524322633//5000000000
w[2] = 28788444589//10000000000
w[4] = 15655711843//10000000000
w[6] = 9787383581//10000000000
w[8] = 393918727//2000000000
w[10] = 315317231//10000000000
w[12] = 59053831//10000000000
w[14] = 11230581//10000000000
w[16] = 2166917//10000000000
w[18] = 50231//1250000000
w[20] = 70091//10000000000
w[22] = 2359//2000000000
w[24] = 77//400000000
