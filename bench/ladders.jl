# Ladders: (problem, label, rungs). Each rung is the keyword NamedTuple passed to the problem
# constructor (and to run_naive / run_aux). The first rung doubles as the warm-up.
const LADDERS = [
    ("lorenz_mean", "lorenz_mean_z", [(degree = d, observable = :z) for d in (2, 4, 6, 8)]),
    ("lorenz_mean", "lorenz_mean_z2", [(degree = d, observable = :z2) for d in (2, 4, 6, 8)]),
    ("lorenz96", "lorenz96_d2", [(n = n, degree = 2) for n in (8, 16, 32, 64, 128, 256, 512, 1024)]),
    ("lorenz96", "lorenz96_x1_d2", [(n = n, degree = 2, observable = :x1sq) for n in (8, 16, 32, 64, 128, 256, 512)]),
    ("lorenz96", "lorenz96_d4", [(n = n, degree = 4) for n in (4, 6, 8, 12, 16, 24, 32, 48, 64, 96)]),
    ("lorenz96", "lorenz96_x1_d4", [(n = n, degree = 4, observable = :x1sq) for n in (4, 5, 6, 8, 12, 16, 24, 32)]),
    ("kolmogorov", "kolmogorov_d2", [(kx = k[1], ky = k[2], degree = 2) for k in
        ((1, 4), (2, 4), (3, 4), (4, 4), (5, 5), (6, 6), (7, 7), (8, 8), (10, 10), (12, 12), (16, 16), (20, 20), (24, 24), (32, 32))]),
    ("ks_galerkin", "ks_d2", [(N = N, degree = 2) for N in (8, 16, 32, 64, 128, 256, 512, 1024)]),
    ("ks_galerkin", "ks_d4", [(N = N, degree = 4) for N in (4, 6, 8, 10, 12, 16, 20, 24, 32)]),
    ("barrier_time", "barrier_vdp", [(degree = d,) for d in (4, 6, 8, 10, 12, 14, 16, 18, 20)]),
    ("lyapunov_sum", "le_duffing_k1", [(system = :duffing, k = 1, degx = a, degz = b) for (a, b) in
        ((2, 0), (2, 2), (4, 0), (4, 2), (4, 4), (6, 2), (6, 4), (8, 2))]),
    ("lyapunov_sum", "le_lorenz_k1", [(system = :lorenz, k = 1, degx = a, degz = b) for (a, b) in
        ((2, 2), (3, 2), (4, 2), (5, 2), (6, 2), (8, 2))]),
    # aux-only LE ladders (keys the naive driver does not take: --method aux)
    ("lyapunov_sum", "le_lorenz_k1_aux", [(system = :lorenz, k = 1, degx = a, degz = 2) for a in (2, 4, 6, 8, 10, 12)]),
    ("lyapunov_sum", "le_lorenz_k2_aux", [(system = :lorenz, k = 2, degx = a, degz = 2) for a in (2, 4, 6, 8, 10)]),
    ("lyapunov_sum", "le_duffing_k1_data", [(system = :duffing, k = 1, degx = a, degz = b, ansatz = :data) for (a, b) in
        ((4, 2), (4, 4), (6, 2), (6, 4), (8, 2), (10, 2))]),
    ("lyapunov_sum", "le_duffing_k1_mech", [(system = :duffing, k = 1, degx = a, degz = b, tangent = :mechanical) for (a, b) in
        ((4, 2), (4, 4), (6, 2), (8, 2), (10, 2), (12, 2), (8, 4))]),
    ("lyapunov_sum", "le_duffing_k1_mech_ball", [(system = :duffing, k = 1, degx = a, degz = b, tangent = :mechanical, ball = 16) for (a, b) in
        ((2, 0), (2, 2), (4, 0), (4, 2), (6, 2), (8, 2), (10, 2))]),
    # P8 aux-only: V constant in x (R has x-degree 2, so the Gram/row sizes stay small)
    ("lyapunov_hamiltonian", "le_ham_k1_aux", [(k = 1, degx = a, degz = b) for (a, b) in ((0, 2), (0, 4), (1, 2), (0, 6))]),
    ("lyapunov_hamiltonian", "le_ham_k2_aux", [(k = 2, degx = 0, degz = b) for b in (2,)]),
    # P8 shifted-spectrum (metric) formulation, report 26: degx = x-degree of the metric U(x)
    ("lyapunov_hamiltonian", "le_ham_k1_shift", [(k = 1, degx = a, degz = 0, formulation = :shifted) for a in (0, 2, 4)]),
    ("lyapunov_hamiltonian", "le_ham_k2_shift", [(k = 2, degx = a, degz = 0, formulation = :shifted) for a in (0, 2)]),
    ("lyapunov_hamiltonian", "le_ham_k3_shift", [(k = 3, degx = a, degz = 0, formulation = :shifted) for a in (0, 2)]),
    ("lyapunov_hamiltonian", "le_ham_k1_shift_ball", [(k = 1, degx = a, degz = 0, formulation = :shifted, ball = true) for a in (0, 2)]),
    ("lyapunov_hamiltonian", "le_ham_k23_shift_ball", [(k = k, degx = 0, degz = 0, formulation = :shifted, ball = true) for k in (2, 3)]),
    ("lyapunov_hamiltonian", "le_ham_shift_proj", [(k = k, degx = 0, degz = 0, formulation = :shifted, proj = true) for k in (1, 2, 3)]),
    # k = 1 below the quadratic metric (0.8287): q-only metrics (Lie(U) linear in p; metric/cap conditions on
    # {V(q) ≤ E}), and the quadratic metric at certificate x-degree 6; heavy rungs run without warm-up
    # cap = 100 makes MOSEK stall (SLOW_PROGRESS, residual ~1e-3) at feasible β just below 0.83; cap = 1000 solves them
    ("lyapunov_hamiltonian", "le_ham_k1_shift_cap", [(k = 1, degx = 2, degz = 0, formulation = :shifted, mball = true, cap = c)
        for c in (1000, 10000)]),
    ("lyapunov_hamiltonian", "le_ham_k1_shift_hi", [(k = 1, degx = 0, degq = 2, degz = 0, formulation = :shifted, mproj = true, cap = 1000),
        (k = 1, degx = 0, degq = 4, degz = 0, formulation = :shifted, mproj = true, cap = 1000, nowarm = true),
        (k = 1, degx = 2, degz = 0, formulation = :shifted, mball = true, xdeg = 6, cap = 1000, nowarm = true)]),
    ("lyapunov_hamiltonian", "le_ham_shift_mball", [(k = k, degx = 2, degz = 0, formulation = :shifted, mball = true) for k in (1, 2, 3)]),
    # SCS (first-order, no dense Schur complement) for the rungs MOSEK cannot hold in 7 GB; the cheap first rung is the warm-up
    ("lyapunov_hamiltonian", "le_ham_shift_scs", [(k = 1, degx = 0, degz = 0, formulation = :shifted, proj = true, solver = :scs),
        (k = 2, degx = 2, degz = 0, formulation = :shifted, mball = true, solver = :scs),
        (k = 3, degx = 2, degz = 0, formulation = :shifted, mball = true, solver = :scs),
        (k = 1, degx = 4, degz = 0, formulation = :shifted, mball = true, solver = :scs)]),
    ("lyapunov_hamiltonian", "le_ham_k23_shift_full", [(k = k, degx = 0, degz = 0, formulation = :shifted, sub = :full) for k in (2, 3)]),
    ("lyapunov_hamiltonian", "p8_trace_constant", [(k = 2, degx = 0, degz = 0, formulation = :trace, rounds = 5)]),
    ("lyapunov_hamiltonian", "p8_trace_coboundary", [(k = 2, degx = 0, degz = 0, formulation = :trace, rounds = 5, vdeg = 2)]),
    ("lyapunov_hamiltonian", "p8_trace_quadratic", [(k = 2, degx = 2, degz = 0, formulation = :trace, rounds = 3, vdeg = 2)]),
    ("lyapunov_hamiltonian", "p8_shift_quadratic", [(k = 1, degx = 2, degz = 0, formulation = :shifted, mball = true, beta = 0.825)]),
    ("lyapunov_hamiltonian", "p8_shift_quartic_q", [(k = 1, degx = 4, degz = 0, formulation = :shifted, metric_support = :q, mball = true, beta = 0.82)]),
    ("lyapunov_hamiltonian", "p8_shift_quartic_mixed", [(k = 1, degx = 4, degz = 0, formulation = :shifted, metric_support = :mixed_q, mball = true, beta = 0.80)]),
    ("lyapunov_hamiltonian", "p8_shift_quartic_scs", [(k = 1, degx = 4, degz = 0, formulation = :shifted, metric_support = :mixed_q, mball = true, beta = beta, solver = :scs, eps = 1e-6, warm_beta = 0.85, max_iters = 6000) for beta in (0.82, 0.76, 0.70, 0.64)]),
    ("lyapunov_hamiltonian", "p8_trace_seed", [(k = 2, degx = 2, degz = 0, formulation = :trace, rounds = 2, vdeg = 2, seed_beta = 0.86)]),
    ("lyapunov_hamiltonian", "p8_shift_quartic_qp", [(k = 1, degx = 4, degz = 0, formulation = :shifted, metric_support = :mixed_qp, mball = true, beta = 0.80)]),
    ("lyapunov_hamiltonian", "p8_trace_seed_target", [(k = 2, degx = 2, degz = 0, formulation = :trace, rounds = 1, vdeg = 2, seed_beta = 0.86, trace_target = target) for target in (1.8, 1.65)]),
    # P8: generic 3-dof Hamiltonian at E = 3; repo's (degx, degz) grid, k = 1, 2, 3 (sums of top k LEs)
    [("lyapunov_hamiltonian", "le_ham_k$k", [(k = k, degx = a, degz = b) for (a, b) in
        ((2, 0), (2, 2), (4, 0), (4, 2), (4, 4), (6, 2))]) for k in (1, 2, 3)]...,
    ("period_lorenz", "period_lorenz", [(degree = d,) for d in (3, 4, 5, 6, 7, 8, 9, 10)]),
]

# Term sparsity (TermSparsity pass, opt-in; report 37). One ladder per mode so that a dense
# memory kill does not stop the sparse ladders: dense (default passes), block (block closure to
# stabilisation: exact), chordal (minimum-degree chordal extension to stabilisation: lossy).
const TS_MODES = [("dense", (;)), ("block", (ts = :block,)), ("chordal", (ts = :chordal,))]
const TS_LADDERS = [
    [("lorenz96", "ts_l96_x1_d2_$tag", [merge((n = n, degree = 2, observable = :x1sq), kw) for n in (32, 64, 128, 256, 512)])
     for (tag, kw) in TS_MODES]...,
    ("lorenz96", "ts_l96_x1_d2_chordal_big", [(n = n, degree = 2, observable = :x1sq, ts = :chordal, nowarm = true) for n in (1024, 2048)]),
    [("lorenz96", "ts_l96_x1_d4_$tag", [merge((n = n, degree = 4, observable = :x1sq), kw) for n in (6, 8, 12, 16, 20, 24, 32)])
     for (tag, kw) in [TS_MODES; ("block1", (ts = :block, ts_steps = 1))]]...,
    [("lorenz_chain", "ts_chain_d2_$tag", [merge((n = n, degree = 2), kw) for n in (4, 8, 16, 32, 64, 128)])
     for (tag, kw) in TS_MODES]...,
    [("lorenz_chain", "ts_chain_d4_$tag", [merge((n = n, degree = 4), kw) for n in (2, 3, 4, 5, 6, 8, 10)])
     for (tag, kw) in TS_MODES]...,
    # the same chain with V restricted to neighbouring units (`vlocal`, a modelling choice)
    [("lorenz_chain", "ts_chain_vl_d2_$tag", [merge((n = n, degree = 2, vlocal = true), kw) for n in (8, 16, 32, 64, 128, 256, 512)])
     for (tag, kw) in TS_MODES]...,
    [("lorenz_chain", "ts_chain_vl_d4_$tag", [merge((n = n, degree = 4, vlocal = true), kw) for n in (3, 4, 5, 6, 8, 10, 12, 16, 24)])
     for (tag, kw) in TS_MODES]...,
    [("ks_galerkin", "ts_ks_d4_$tag", [merge((N = N, degree = 4), kw) for N in (8, 12, 16, 20, 24)])
     for (tag, kw) in TS_MODES]...,
    [("kolmogorov", "ts_kolmo_d2_$tag", [merge((kx = k, ky = k, degree = 2), kw) for k in (4, 5, 6, 8)])
     for (tag, kw) in [("dense_sym", (;)); [(t, merge(kw, (nosym = true,))) for (t, kw) in TS_MODES]]]...,
    # P8 shifted spectrum, quadratic metric U(x) on the ball (k = 2 ran out of memory dense, report 26)
    [("lyapunov_hamiltonian", "ts_p8_shift_mball_$tag", [merge((k = k, degx = 2, degz = 0, formulation = :shifted, mball = true, nowarm = true), kw)
        for k in (1, 2)]) for (tag, kw) in TS_MODES]...,
    # single feasibility SDPs at fixed β (cap 1000 avoids the cap-100 stalls of report 26); the
    # margin s gives the bound β − s/(2·cap) when positive. --keep-going: an infeasible probe is a result
    [("lyapunov_hamiltonian", "ts_p8_fixed_$tag", [merge((k = k, degx = 2, degz = 0, formulation = :shifted, mball = true, cap = 1000,
        beta = b, nowarm = true), kw) for (k, b) in ((1, 1.2), (1, 0.9), (2, 2.4), (2, 2.0))]) for (tag, kw) in TS_MODES]...,
    # k = 2 with SCS (no dense Schur complement) at one fixed β: dense vs chordal
    [("lyapunov_hamiltonian", "ts_p8_scs_$tag", [merge((k = 2, degx = 2, degz = 0, formulation = :shifted, mball = true, cap = 1000,
        beta = 2.4, solver = :scs, eps = 1e-5, nowarm = true), kw)]) for (tag, kw) in TS_MODES if tag != "block"]...,
]
append!(LADDERS, TS_LADDERS)
