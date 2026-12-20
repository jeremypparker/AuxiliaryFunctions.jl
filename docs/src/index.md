# AuxiliaryFunctions.jl

AuxiliaryFunctions.jl is a JuMP extension [LubinEtAl2023](@cite) for computing sums-of-squares (SOS) bounds for polynomial ODEs. It supports time averages, barriers, sums of Lyapunov exponents, and lower bounds on periods. You write inequalities involving auxiliary functions and the package compiles them to a semidefinite program.

The approach follows the auxiliary-function framework of [ChernyshenkoEtAl2014](@citet) and [FantuzziEtAl2016](@citet). Polynomial inequalities are replaced by SOS conditions, which are semidefinite constraints [Parrilo2003, Lasserre2001](@cite). The package compiles these to MathOptInterface [LegatEtAl2022](@cite) directly, instead of going through a general SOS layer such as SumOfSquares.jl [LegatEtAl2017](@cite).

## Installation

In a Julia project, add the package from GitHub and install JuMP and Clarabel for the examples.

```julia
using Pkg
Pkg.add(url = "https://github.com/jeremypparker/AuxiliaryFunctions.jl.git")
Pkg.add(["JuMP", "Clarabel"])
```

`AuxModel` accepts any JuMP-compatible optimizer that supports the cones in the compiled problem. These examples use Clarabel [GoulartChen2026](@cite). The repository's benchmarks use MOSEK [MOSEK](@cite).

## First bound

Minimize an upper bound `B` on the long-time average of the third coordinate of the Lorenz system [Lorenz1963](@cite).

```@example lorenz
using AuxiliaryFunctions, JuMP, Clarabel
f = PolyDynamics(3) do (x, y, z)
    [10(y - x), x * (28 - z) - y, x * y - (8 // 3) * z]
end
m = AuxModel(Clarabel.Optimizer)
set_silent(m)
x = state!(m, f)
V = auxfunction!(m, :V, Poly(x; deg = 4))
@variable(m, B)
condition!(m, B - x[3] - Lie(V) >= 0)
@objective(m, Min, B)
optimize!(m)
@assert is_solved_and_feasible(m) # hide
@assert isapprox(value(B), 27; atol = 1e-3) # hide
round(value(B); digits = 3)
```

The numerical bound is approximately 27. The two nonzero equilibria attain that value. [Goluskin2018](@citet) computes bounds of this kind on many time-averaged moments of the Lorenz system. See [Time averages](@ref) for the argument behind the inequality and a sparse quadratic example.

## Building these docs

From a checkout, instantiate the docs environment and run Documenter. Use Julia 1.11 or later for this environment's local package source entry.

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
julia --project=docs docs/make.jl
```
