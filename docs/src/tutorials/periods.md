# Periods and parameter search

For a nonconstant periodic trajectory, choose observations `w` and let `g = Lie.(w)`. Each component of `g` has zero mean over the period. With a constant positive semidefinite matrix `Q`, impose

```math
C g^\top Q g - (L_f g)^\top Q (L_f g) + L_f V \ge 0.
```

Integration and the periodic Wirtinger inequality give `T ≥ 2π / √C` provided the integral of `gᵀQg` on the orbit is positive. This framework is due to [ParkerGoluskin2025Periods](@citet), who apply it to the Lorenz and Hénon–Heiles systems. For the unit harmonic oscillator, `w = x` and a positive definite `Q` give this property on every nonconstant orbit.

```@example period
using AuxiliaryFunctions, JuMP, Clarabel

m = AuxModel(Clarabel.Optimizer)
set_silent(m)
x = state!(m, PolyDynamics(x -> [x[2], -x[1]], 2))
g = Lie.(x)
@variable(m, Q[1:2, 1:2], PSD)
@constraint(m, Q[1, 1] + Q[2, 2] == 2)
@constraint(m, Q[1, 2] == 0)
@constraint(m, Q[1, 1] == Q[2, 2])  # Q = I for this example
@variable(m, C in Parameter(2.0))
V = auxfunction!(m, :V, Poly(x; deg = 2))
condition!(m, C * quad(g, Q) - quad(Lie.(g), Q) + Lie(V) >= 0)
margin = gram_margin!(m; cap = 1.0)
@objective(m, Max, margin)
compile!(m)

set_parameter_value(C, 1.5)
optimize!(m)
round(value(margin); digits = 3)
```

`quad(g, Q)` builds the Gram form. Increasing `C` preserves feasibility because `Q` is PSD. Re-solving after `set_parameter_value` refreshes the affected coefficients in the compiled model. [`minimize_parameter!`](@ref) uses a bracketed search on the Gram margin and screens the feasible end by default.

```@example period
r = minimize_parameter!(m, C, margin; lo = 0.5, hi = 2, rtol = 1e-4)
@assert r.feasible && r.check.screened # hide
@assert 1 <= r.value <= 1.001 # hide
(; C = round(r.value; digits = 3), period = round(2π / sqrt(r.value); digits = 3))
```

The reported period bound is close to the oscillator's period `2π`. The lower end `r.lo` is a search endpoint. A failed probe can reflect numerical accuracy or screen coverage. To inspect the model at the retained endpoint, restore `r.value` with `set_parameter_value` and solve again, since the model holds the last probe.
