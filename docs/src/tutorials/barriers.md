# Barriers and reachability

## Avoiding an unsafe set

For `ẋ = -x`, start in `|x| ≤ 1/2` and exclude `|x| ≥ 1`. An auxiliary function `V` starts at or below zero, stays nonincreasing, and is at least one on the unsafe set. Such a function is a barrier certificate [PrajnaJadbabaie2004](@cite). A feasibility solve finds its coefficients.

```@example barrier
using AuxiliaryFunctions, JuMP, Clarabel

m = AuxModel(Clarabel.Optimizer)
set_silent(m)
x = state!(m, PolyDynamics(x -> [-x[1]], 1))
V = auxfunction!(m, :V, Poly(x; deg = 2))
condition!(m, -V >= 0; on = Ball(x, 1 // 2))
condition!(m, V - 1 >= 0; on = BasicSet(x[1]^2 - 1))
condition!(m, -Lie(V) >= 0)
optimize!(m)
@assert is_solved_and_feasible(m) # hide
termination_status(m)
```

## Bounding a terminal state

For `ẋ = 1` and `|x(0)| ≤ 1/4`, bound `x(1)` with a time-dependent function. `at` fixes time at an endpoint, and `∂t(V) + Lie(V)` is the derivative along a trajectory. The three inequalities give `x(1) ≤ V(1, x(1)) ≤ V(0, x(0)) ≤ B`. [FantuzziGoluskin2020](@citet) use such time-dependent auxiliary functions to bound the largest value of an observable along trajectories over a finite or infinite time interval.

```@example terminal
using AuxiliaryFunctions, JuMP, Clarabel
using LinearAlgebra: ×

m = AuxModel(Clarabel.Optimizer)
set_silent(m)
x = state!(m, PolyDynamics(x -> [1], 1))
t = time!(m, 1)
V = auxfunction!(m, :V, Poly([x; t]; deg = 1))
@variable(m, B)
condition!(m, B - at(V, t => 0) >= 0; on = Ball(x, 1 // 4))
condition!(m, at(V, t => 1) - x[1] >= 0)
condition!(m, -∂t(V) - Lie(V) >= 0; on = Interval(0, 1) × FreeSet())
@objective(m, Min, B)
optimize!(m)
@assert is_solved_and_feasible(m) # hide
@assert isapprox(value(B), 1.25; atol = 1e-4) # hide
round(value(B); digits = 3)
```

To bound an observable at every time, impose `V - Φ >= 0` on the full time–state domain in place of the terminal inequality. With a restricted state domain, the derivative condition applies while the trajectory stays inside it.
