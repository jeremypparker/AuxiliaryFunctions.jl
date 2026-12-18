# AuxiliaryFunctions.jl: development contract

This is the shared contract between the agents building the package. The design is in [../toolchain_design.md](../toolchain_design.md).

## Goal of the first milestone

Produce numerical bounds that are **demonstrably better** than the naive chain (DynamicPolynomials → SumOfSquares → MOSEK) on an end-to-end suite of problems. "Better" means at least one of:
- reaching a larger n or degree;
- the same bound in less time or memory;
- a tighter or more reliable bound at the same size.

Validated numerics come later. For now, ordinary floating-point SDP solutions are enough. Exact arithmetic (Rational or mod-p) is still used inside the compiler wherever it decides **structure**: cancellations, kernels, forced zeros ([18](../agent_reports/18_structured_polynomials_opus.md)).

## Layout and ownership

```
AuxiliaryFunctions.jl/
  Project.toml            package environment (owned by core)
  src/                    the package (owned by core; pass agents add src/passes/*.jl)
  test/runtests.jl        unit tests + e2e tests (core; everyone may add test files)
  test/e2e/               one file per suite problem, written against the package API
  examples/
    problems/             shared problem data: one file per problem (owned by suite)
    naive/                naive SumOfSquares+MOSEK baselines (owned by suite)
    auxfn/                the same problems via AuxiliaryFunctions (`aux` is a reserved Windows name; `--method aux` is an alias)
  bench/
    Project.toml          benchmark environment: SumOfSquares, DynamicPolynomials, MosekTools,
                          plus AuxiliaryFunctions via a [sources] path
    run.jl                harness: runs naive and aux ladders, writes bench/results/*.csv
    results/              CSVs and a generated summary table
```

## Problem data format (examples/problems)

Every problem file is plain Julia with **no dependency on the package or on SumOfSquares**. It defines a function that returns a NamedTuple describing the problem:
- dynamics as sparse exact polynomial terms;
- observable;
- sets;
- degrees;
- size parameters;
- any reference values from the literature.

The format is defined in `examples/problems/README.md` (suite agent). Both `naive/` and `auxfn/` consume these files, so the two runs always solve the same mathematical problem.

## Result record

Every run, naive or aux, returns or writes one row:

`problem, method, params, n, degree, bound, status, build_s, solve_s, total_s, peak_gb, n_psd_blocks, max_block, n_rows, notes`

## Rules

- Do not modify anything outside `AuxiliaryFunctions.jl/` except your own report in `../agent_reports/`. Repositories under `C:/Users/jparker002/projects/` other than this folder are **read-only**.
- Julia: `C:/Users/jparker002/.julia/juliaup/julia-1.13.1+0.x64.w64.mingw32/bin/julia.exe`. MOSEK is licensed.
- The machine has 32 GB RAM and is shared. Keep any single process under about 8 GB: use time and memory guards in ladders, and stop only processes you started.
- Use test-driven development: write the test (e2e or unit) first, watch it fail, then implement.
