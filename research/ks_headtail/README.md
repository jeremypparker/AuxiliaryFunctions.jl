# Head/tail certificates for odd Kuramoto–Sivashinsky (review 28, §B1, §B2, §B10)

The bound is proved by a small exact certificate on a spectral head plus an analytic exterior estimate.
No object of size N is ever built, so one proof covers every truncation N ≥ N₀ at once.

| file | what |
|---|---|
| `KSHeadTail.jl` | Quadratic V = aE + Σ w_j b_j. Contains the §B1 banded residual, the exact exterior verifier `verify_uniform` and the B10 replay. The search is `search_quadratic`, MOSEK on the head LMI in the small-parameter (dual) orientation, followed by `rationalize_cert`. It also has a generic `solve_lmi_dual` and a Float banded LDL used only as a consistency check. |
| `QuarticHeadTail.jl` | Quartic V = aE + cE² + Σ_{j≤l} e_j E b_j + P_{≤3}(b_1..b_l) + Σ_{l<j≤J} w_j b_j. E is lifted to an independent variable, so the residual is quadratic in the modes above l. The head is an SOS in (z, E, h_{≤K}); the tail argument uses polynomial band budgets τ_k(z,E) and an exact Ω-test. Contains `solve` and the exact `verify`. |
| `b10_replay.py` | The review's Python replay, extracted verbatim. |
| `quadratic_scan.jl` | Task 1 tables, written to `results/quadratic_scan.md`. |
| `quartic_dictionary.jl` | Global SOS of the head/totals dictionaries through the package `Span` path, written to `results/quartic_dictionary_*.md`. |
| `quartic_scan.jl` | Finite matched-N tables and uniform certificates, written to `results/quartic_scan_*.md`. |
| `quartic_tighten.jl` | The tightest verified uniform U, written to `results/quartic_tighten.md`. |
| `quartic_certificate.jl` | `make` stores a certificate. `replay` re-verifies a stored certificate exactly, without a solver. |
| `b1_variants.jl` | DD, scaled DD and exchange compared with the head SDP, written to `results/b1_variants.md`. |

Tests: `test/test_ks_headtail.jl` and `test/test_ks_quartic_headtail.jl`. Both check every formula used here coefficient by coefficient against the exact Lie derivative of `examples/problems/ks_galerkin.jl`.

Run from the worktree root: `julia --project=test research/ks_headtail/<script>.jl`.
