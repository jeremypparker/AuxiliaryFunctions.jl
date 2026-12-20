# Time averages

On a bounded trajectory the time average of `Lie(V)` tends to zero, since its integral is the change in `V`. Thus `B - Φ - Lie(V) >= 0` implies an upper bound `B` on the limit superior of the average of `Φ`. For a lower bound, require `Φ + Lie(V) - B >= 0` and maximize `B`. This is the time-average method of [ChernyshenkoEtAl2014](@citet) and [FantuzziEtAl2016](@citet). When trajectories stay in a compact set, optimizing over all auxiliary functions gives arbitrarily sharp bounds [TobascoGoluskinDoering2018](@cite). The [first bound](@ref "First bound") uses the upper-bound form with `Φ = x[3]`.

For a spatial discretization or a ring model with many sparse quadratic terms, pass the nonzero entries to [`QuadraticDynamics`](@ref). Here a six-site Lorenz–96 ring [Lorenz2006](@cite) at forcing 8 uses periodic indices. The tuples in the quadratic list give the equation, the two factors and the coefficient.

```@example l96
using AuxiliaryFunctions, JuMP, Clarabel

n = 6
site(i) = mod1(i, n)
linear = [(i, i, -1) for i in 1:n]
quadratic = [(i, site(i + 1), site(i - 1), 1) for i in 1:n]
append!(quadratic, [(i, site(i - 2), site(i - 1), -1) for i in 1:n])

m = AuxModel(Clarabel.Optimizer)
set_silent(m)
x = state!(m, QuadraticDynamics(fill(8, n), linear, quadratic))
symmetry!(m, SignedPerm([site(i + 1) for i in 1:n], ones(Int, n)))
energy = (1 // (2n)) * sum(xi^2 for xi in x)
V = auxfunction!(m, :V, Poly(x; deg = 2))
@variable(m, B)
condition!(m, B - energy - Lie(V) >= 0)
@objective(m, Min, B)
optimize!(m)
@assert is_solved_and_feasible(m) # hide
@assert isapprox(value(B), 32; atol = 1e-3) # hide
round(value(B); digits = 3)
```

The cyclic shift preserves the dynamics and the observable. The compiler uses it to reduce the SOS program [GatermannParrilo2004](@cite). The energy per site at the uniform equilibrium `x[i] = 8` is 32, which is also the sharp bound. For a domain-restricted bound, supply `on = BasicSet(...)` and justify that the trajectories of interest stay in that domain.
