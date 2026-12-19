# Checking certificates

[`check_certificate`](@ref) screens the current solution of a compiled model. It recomputes coefficient residuals in `BigFloat` and looks for one joint correction of the Gram matrices and shared auxiliary-function coefficients. The correction solve and eigenvalue tests use floating-point arithmetic, so a passing screen is numerical evidence.

```@example screen
using AuxiliaryFunctions, JuMP, Clarabel

m = AuxModel(Clarabel.Optimizer)
set_silent(m)
x = state!(m, PolyDynamics(x -> [-x[1]], 1))
V = auxfunction!(m, :V, Span([x[1]^2]))
condition!(m, 1 + x[1]^2 - Lie(V) >= 0; name = "positive residual")
t = gram_margin!(m; cap = 1 // 2)
@objective(m, Max, t)
optimize!(m)

c = check_certificate(m)
@assert c.screened && c.coverage.checked == c.coverage.total == 1 # hide
(; c.screened, checked = c.coverage.checked, total = c.coverage.total,
   positive_margin = c.min_eig_gram > 0)
```

- `screened` requires full coverage and a residual correction within each Gram block's positive margin. Boundary solutions can fail this test even when the solver reports success.
- `coverage` counts checked and total conditions. `coverage.skipped` lists exclusions such as orbit-representative rows, symmetry-adapted Gram blocks and equality multipliers.
- `resid_inf` measures the largest covered coefficient residual before row equilibration. `absorb_ratio` compares the Gram corrections with the available margins.

For example, keep an equality multiplier by removing [`IdealReduce`](@ref) and check the resulting certificate.

```@example skipped
using AuxiliaryFunctions, JuMP, Clarabel

m = AuxModel(Clarabel.Optimizer)
set_silent(m)
x = state!(m, PolyDynamics(x -> [-x[1]], 1))
set_passes!(m, filter(p -> !(p isa IdealReduce), default_passes()))
@variable(m, B)
condition!(m, B - x[1] >= 0; on = BasicSet(; eqs = [(x[1] - 1) * (x[1] - 2)]),
    name = "on two points")
@objective(m, Min, B)
optimize!(m)
@assert is_solved_and_feasible(m) # hide
@assert isapprox(value(B), 2; atol = 1e-5) # hide
c = check_certificate(m)
@assert !c.screened && c.coverage.checked == 0 && c.coverage.total == 1 # hide
(; c.screened, c.coverage.skipped)
```

[Research certificates](@ref) points to exact replays for specific saved witnesses.
