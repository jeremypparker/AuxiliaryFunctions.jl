# AuxiliaryFunctions.jl

[![CI](https://github.com/jeremypparker/AuxiliaryFunctions.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/jeremypparker/AuxiliaryFunctions.jl/actions/workflows/CI.yml)
[![Docs (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://jeremypparker.github.io/AuxiliaryFunctions.jl/dev/)

A Julia package for formulating **auxiliary-function methods** for ODEs and solving them by sums-of-squares (SOS) programming. Supported methods:
- time-average bounds;
- barrier functions, including time-dependent ones;
- bounds on sums of Lyapunov exponents;
- lower bounds on periods.

The target is ODEs with many variables at moderate degree, such as Galerkin truncations of PDEs.

The methods for Lyapunov exponent sums and periods follow Parker & Goluskin ([arXiv:2510.14870](https://arxiv.org/abs/2510.14870), [arXiv:2510.13650](https://arxiv.org/abs/2510.13650)). The [references page](https://jeremypparker.github.io/AuxiliaryFunctions.jl/dev/references/) of the documentation lists the papers behind each method and example.

You state the conditions with operators such as `Lie`, `∂t` and `growth`, acting on function-valued unknowns over semialgebraic sets. The package compiles them into a reduced conic program and solves it with any MathOptInterface solver.

> **Status: research code.** The API will change. The package provides numerical SDP checks through `check_certificate`. The research scripts below also replay selected bounds in exact arithmetic.

## Example

```julia
using AuxiliaryFunctions, JuMP, MosekTools

lorenz = PolyDynamics(3) do x
    σ, ρ, β = 10, 28, 8 // 3
    [σ * (x[2] - x[1]), x[1] * (ρ - x[3]) - x[2], x[1] * x[2] - β * x[3]]
end

m = AuxModel(Mosek.Optimizer)
x = state!(m, lorenz)
V = auxfunction!(m, :V, Poly(x; deg = 4))
@variable(m, B)
condition!(m, B - x[3] - Lie(V) >= 0)     # time average of z ≤ B on every bounded trajectory
@objective(m, Min, B)
optimize!(m)
value(B)                                  # 27.0000007 (sharp value ρ − 1 = 27)
```

The model is an ordinary JuMP model, so scalar variables, PSD matrices, `Parameter`s, objectives and solver attributes all work as usual.

## How it works

1. **Modelling layer** (a JuMP extension). It provides:
   - states with structured dynamics (`QuadraticDynamics` for large sparse quadratic systems, `PolyDynamics` for general ones);
   - time variables, tangent and projective (`Compound`) fibres;
   - ansätze: `Poly`, `Span`, `Bernstein`, `⊕`, `⊗`;
   - `condition!(m, e >= 0; on = S)`, with S a `BasicSet`, `Ball` or a product with an `Interval`;
   - `quad(a, Q)`, and declared symmetries and forced zeros.
2. **Exact IR.** Each condition becomes an exact sparse affine map from decisions to coefficients. It is built by index arithmetic and never by expanding polynomials. Structure is decided in exact (rational or mod-p) arithmetic.
3. **Passes** (`src/passes/`):
   - exact top-degree cancellation;
   - orbit-representative rows and Wedderburn/character blocks for symmetry groups;
   - sign blocks;
   - Newton-polytope Gram bases;
   - homogenisation of projective fibres, which removes the sphere multiplier;
   - ideal normal forms;
   - forced zeros (facial reduction);
   - row and Gram scaling.
4. **Lowering** to plain MOI PSD and equality constraints, solved by any conic solver.

## Benchmarks

`examples/problems/` contains eight end-to-end problems in a package-independent format:
- Lorenz mean bounds;
- Lorenz-96;
- Kolmogorov flow Galerkin;
- Kuramoto–Sivashinsky Galerkin;
- a time-dependent barrier;
- Lyapunov-exponent sums for Lorenz, Duffing and a generic 3-dof Hamiltonian;
- Lorenz periods.

`examples/naive/` solves each one with the conventional DynamicPolynomials → SumOfSquares → MOSEK chain, and `examples/auxfn/` solves each with this package.

```
julia --project=bench bench/run.jl <ladder> --method naive|auxfn --mem 7
```

The harness runs each rung in a fresh process with time and memory limits, checks every bound against reference values, and writes `bench/results/SUMMARY.md`. Examples (MOSEK, 7–8 GB per process):

| problem | naive chain | this package |
|---|---|---|
| Lorenz-96, quadratic V | n = 128 in 35 s; out of memory at 256 | n = 1024 in 23 s |
| Lorenz-96, quartic V | stalls from n = 6 | n = 48 |
| Kolmogorov Galerkin, quadratic V | (5,5) in 92 s; out of memory at (6,6) | (16,16) in 71 s |
| Kuramoto–Sivashinsky, quartic V | stalls or out of memory | N = 24 in 56 s |
| Lorenz leading Lyapunov exponent | (2,2) only | degree (12,2) |
| Lorenz minimal period | returns invalid bounds at several degrees | valid at every degree |

## Research: head/tail and local certificates

- Odd Kuramoto–Sivashinsky at viscosity $4/49$ has uniform upper bounds on mean energy of 110.29177 for Galerkin cutoffs $N \ge 24$ (quadratic) and 38.8825 for $N \ge 7$ (quartic, exactly $15553/400$). [KS certificates](research/ks_headtail/README.md)
- For Kolmogorov flow at $Re=30$, the cubic Fourier head gives an exact lower bound of 0.050139770 on mean dissipation for every square cutoff $N \ge 12$. The tested quartic lift gave 0.050139709. At cutoff $(2,4)$, the largest tested small head recovered about 9% of the numerical gain from the full quartic SDP. The tested two-mass dual reconstruction fails the lifted enstrophy moment equations. [Exact replay](research/kolmogorov_headtail/replay_lifted.jl) · [Dual test](research/kolmogorov_headtail/dual_obstruction.jl)
- For Lorenz–96 at $F=8$, the mean squared neighbour difference (`:diffsq`) has an exact quadratic upper bound of 45.21324405 for $n \ge 4$. Quartic local stencils showed no gain in the tested models. Fourier heads recover part of the finite-ring quartic gain, but a fixed number of modes cannot improve the best uniform quadratic bound in the tested dictionary. Local bounds on the single-site defect $x_1^2$ grow linearly with ring size. A Fourier head certifies an upper bound of 249 at $n=16$. [Local certificates](research/l96_local/README.md) · [Fourier verification](research/l96_local/fourier_verify.jl)
- For the P8 Hamiltonian at $E=3$, numerical SOS checks give 0.695040 for the largest Lyapunov exponent and a direct trace-threshold bound of 1.587050 for the top-two sum. Ordering gives the stronger bound 1.390080 by doubling the largest-exponent bound. The zero symplectic pair gives the same upper bound for the top-three sum. [Benchmark results](bench/results/lyapunov_hamiltonian.csv)

## Running the tests

```
cd test
julia --project=. -e 'include("runtests.jl")'
```

The end-to-end tests need MOSEK. Set `AUX_SKIP_E2E=1` to run only the unit tests.

## Layout

| Path | Contents |
|---|---|
| `src/core` | packed monomials, exact sparse polynomials, dynamics kernels |
| `src/model` | the JuMP modelling layer |
| `src/ir` | IR construction |
| `src/passes` | compiler passes; the pass interface is documented in `src/passes/README.md` |
| `src/lower.jl` | MOI lowering |
| `src/check.jl` | a-posteriori certificate check |
| `examples/problems` | benchmark problem data |
| `examples/naive` | baselines |
| `examples/auxfn` | package drivers |
| `bench/` | benchmark harness and results |
