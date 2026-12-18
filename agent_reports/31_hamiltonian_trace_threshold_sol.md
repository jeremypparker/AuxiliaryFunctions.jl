# P8 Hamiltonian Lyapunov bounds at E = 3

The best direct trace-threshold bound for the top-two sum was **1.587050**, compared with the previous primitive-compound benchmark of 2.111. The best shifted bound for the largest exponent was **0.695040**, compared with 0.829. The ordering of the exponents also gives **1.390080** for the top-two sum by doubling the checked k=1 bound. The same upper bound applies to the top-three sum because the regular P8 energy surface has a zero symplectic pair.

The Benettin/QR estimates in report 25 are 0.16637 and 0.23406 for k=1 and k=2. The axial periodic orbit in `d9e0004` has a validated positive exponent in [0.0774991251, 0.0774991298], with one hyperbolic pair and one elliptic transverse pair. Its lower endpoint is a rigorous lower witness for both maxima. The underlying script is [axial_orbit_validated.jl](../examples/auxfn/axial_orbit_validated.jl).

## Checked upper bounds

The residual column is the largest absolute coefficient-matching residual. The eigenvalue column is the smallest eigenvalue among the Gram blocks. The table rounds upper bounds upward. These are numerical SOS checks. The axial lower witness uses interval arithmetic.

| k | P8 certificate | Upper bound | Max residual | Min Gram eigenvalue | Peak GiB |
|---|---|---:|---:|---:|---:|
| 2 | Constant diagonal control, P = diag(7I,I) | 2.591038 | 4.36e−8 | 1.79e−10 | 1.16 |
| 2 | Constant metric alternation | 2.565437 | 5.81e−7 | 7.26e−10 | 1.16 |
| 2 | Constant metric alternation with scalar coboundary | 2.523139 | 8.43e−7 | 3.05e−10 | 1.15 |
| 2 | Seeded quadratic metric, fixed-bound start at 1.80 | 1.669494 | 3.34e−6 | 7.31e−10 | 2.79 |
| 2 | Seeded quadratic metric, fixed-bound start at 1.65 | **1.587050** | 4.17e−6 | 5.42e−10 | 2.35 |
| 1 | Mixed quartic, MOSEK, β = 0.80 | 0.795078 | 1.0091e−4 | 6.44e−10 | 4.79 |
| 1 | Mixed quartic, warm SCS, β = 0.82 | 0.815002 | 2.30e−9 | −1.55e−7 | 1.69 |
| 1 | Mixed quartic, warm SCS, β = 0.76 | 0.755003 | 1.66e−9 | −3.00e−7 | 1.66 |
| 1 | Mixed quartic, warm SCS, β = 0.70 | 0.695040 | 2.15e−8 | −5.41e−6 | 1.65 |

The doubled k=1 bound inherits the coefficient residual and Gram eigenvalue of the best shifted rung. The peak values cover the entire worker, including any metric seed.

## Trace threshold

The trace-threshold API works in the original six-dimensional tangent space. Write $S_P=(L_fP+A^TP+PA)/2$, with $A=Df$. With $Z\succeq0$ and a symmetric fixed reference $R$, the SDP imposes
$
PZR+RZP-RZR \succeq S_P-\tau P, \qquad
k\tau+\mathrm{tr}(PZ)+L_fv\le U.
$
The first left-hand side is below $PZP$, with difference $(P-R)Z(P-R)\succeq0$. Thus $Y_0=PZP$ satisfies the trace-threshold inequalities from report 28 B8, and its normalized trace is $\mathrm{tr}(PZ)$. For fixed constant $P=R$, this recovers the pilot's formulation. Fixing one block at a time makes both subproblems affine. The metric step rechecks the positivity of the rounded $Z$ and imposes a positive floor on $P$. The bounded scalar coboundary integrates to an endpoint term. [Trace-threshold implementation](../src/trace_threshold.jl)

The constant runs used the $q$-projection for the matrix tests. With a quadratic coboundary, the scalar test worked modulo $H-3$. Starting quadratic alternation from the optimized constant metric gave a stalled first metric step under the original acceptance rule. Initializing from a checked quadratic shifted metric at β = 0.86 worked better. A fixed-bound feasibility solve supplied a feasible $(Z,\tau)$ before metric alternation. At the 1.65 start, the metric update reached 1.641659 with coefficient residual 3.95e−6 and minimum Gram eigenvalue 4.31e−11. The following frozen-metric solve reached 1.587050. MOSEK reported slow progress at the two best seeded values. The reported models meet the P8 acceptance thresholds of residual at most 1e−5 and Gram eigenvalue at least −1e−7.

## Quartic shifted metric

The useful ansatz retained a full quadratic metric in $(q,p)$ and added degree-three and degree-four terms in $q$. The shifted condition used the energy ideal. Restricting its Gram roots to at most one momentum factor kept the shifted matching system to 9,492 rows. The quadratic seed for SCS used β = 0.85. The warm start embedded 10,626 Gram entries in the larger basis and initialized the reduced decisions in the quartic model.

The numerical defect check reconstructs the matching identity in normal form from the decisions and Gram matrices, including the rows removed by presolve. It bounds the weighted residual and any negative Gram contribution on the enclosing P8 ball and the unit tangent sphere. With defects $(d_m,d_c,d_s)$ for the metric, cap and shifted conditions, respectively, $d_m<1$ preserves positivity and the reported bound is
$
\beta-\frac{s-d_s}{2(C+d_c)}.
$
The β = 0.70 SCS trial had margin close to one and defects $(1.78\times10^{-10},2.62\times10^{-10},7.9983\times10^{-3})$. The MOSEK run at β = 0.80 had a shifted defect of 0.01544 after reconstruction and also retained enough margin. A full quadratic trial at β = 0.825 stalled. An enrichment that also added momentum-linear cubic and quartic terms initially missed the raw residual tolerance at β = 0.80. The smaller mixed ansatz met the target with the defect check. The additional warm SCS trial at β = 0.64 reached its 130-second solver limit without an accepted certificate. Its coefficient residual reached 3.33e−5 and the smallest Gram eigenvalue was −3.53e−4.

A purely $q$-dependent metric cannot reach 0.829 in this shifted formulation. At $q=(1,0,1)$, $V=14/5<3$, so both opposite momenta are available. The average shifted inequality cancels $L_fP(q)$ and leaves a constant-metric inequality for $Df(q)$. The unit vector $(1,0,-1)/\sqrt2$ has Hessian Rayleigh quotient $-19/20$, so $Df(q)$ has a real eigenvalue at least $\sqrt{19/20}$. This bounds β from below for any $q$-only metric. The numerical pure-$q$ trial reached 8.37 GiB before returning without a certificate because the original Windows memory monitor relied on `tasklist`, which the sandbox denied. The harness now reads the worker's peak working set with the Windows process API and stops the worker if the memory reading fails or crosses the cap.

## Cached bisection and verification

The shifted-spectrum API compiles the polynomial program and Gram structure once. An independent ansatz represents $2\beta U$, with one vector equality linking its coefficients to the metric. Changing β updates that equality on the existing model. The link is included in the a-posteriori checks. The feasible-side model is restored before returning if a later probe overwrote its solution. This reuses the Julia compiler output. A solver backend can still recopy the modified conic model. The regression test crosses β = 0, compares the margins with fresh feasibility solves, and verifies a single setup call during successful bisection. [Shifted-spectrum implementation](../src/shifted.jl)

The full Julia suite passed 305 tests. A separate run of the final trace tests passed 23 tests, including the fixed-target solve with a polynomial metric on an invariant circle. The benchmark ladder labels and coefficient checks are recorded in [lyapunov_hamiltonian.csv](../bench/results/lyapunov_hamiltonian.csv). Runs used the ham2 worktree, the Julia 1.13.1 executable and the `bench` environment. The benchmark entry point is `bench/run.jl` with `--method aux --mem 7 --no-warmup`. On a read-only Julia depot, start Julia with `--compiled-modules=existing`.

The `ham2` branch is based on `d9e0004`. The package APIs, regression tests, P8 drivers, benchmark rows and this report are committed on that branch. The pre-existing untracked files under `examples/aux/` were left in place.
