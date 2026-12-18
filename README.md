# AuxiliaryFunctions.jl

A Julia package for formulating **auxiliary-function methods** for ODEs and solving them by sums-of-squares (SOS) programming. Supported methods:
- time-average bounds;
- barrier functions, including time-dependent ones;
- bounds on sums of Lyapunov exponents;
- lower bounds on periods.

The target is ODEs with many variables at moderate degree, such as Galerkin truncations of PDEs.

You state the conditions with operators such as `Lie`, `∂t` and `growth`, acting on function-valued unknowns over semialgebraic sets. The package compiles them into a reduced conic program and solves it with any MathOptInterface solver.

> **Status: research code.** The API will change. Bounds are floating-point SDP solutions with a numerical a-posteriori check (`check_certificate`). They are not yet rigorously validated.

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
