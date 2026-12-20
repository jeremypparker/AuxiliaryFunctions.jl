# Lyapunov exponent sums

The linearized dynamics on the `k`th exterior power describe the growth of `k`-dimensional volumes. Bounding their largest growth rate bounds the sum of the top `k` Lyapunov exponents. Both methods on this page follow [ParkerGoluskin2025LE](@citet), which extends the auxiliary-function bounds on the largest Lyapunov exponent of [OeriGoluskin2023](@citet) to sums of exponents and to the Lyapunov dimension. For a diagonal test system with rates −1, −2 and −4, the top-two sum is −3.

## Projective fibre

[`Compound`](@ref) constructs the exterior-power dynamics. `ProjectiveSphere()` normalizes the direction, and `growth(z)` gives the instantaneous logarithmic growth on that sphere. This expresses the sum as a time average on an augmented system. Here the auxiliary function depends only on the fibre direction.

```@example projective
using AuxiliaryFunctions, JuMP, Clarabel
using LinearAlgebra: ×

f = PolyDynamics(x -> [-x[1], -2x[2], -4x[3]], 3)
m = AuxModel(Clarabel.Optimizer)
set_silent(m)
x = state!(m, f)
z = fibre!(m, Compound(x, 2); domain = ProjectiveSphere())
V = auxfunction!(m, :V, Homogeneous(z, 2) / q(z))
@variable(m, B)
condition!(m, B - growth(z) - Lie(V) >= 0; on = FreeSet() × fibre_domain(z))
@objective(m, Min, B)
optimize!(m)
@assert is_solved_and_feasible(m) # hide
@assert isapprox(value(B), -3; atol = 1e-4) # hide
round(value(B); digits = 3)
```

`q(z)` is the squared Euclidean norm. Dividing a degree-two ansatz by it gives a scale-invariant function and preserves the sphere derivative of the numerator. For state-dependent problems, tensor a state ansatz with the fibre ansatz using `⊗`.

## Shifted metric

Use a linear fibre for [`shifted_spectrum_bound`](@ref). It searches a range of shifts for a positive quadratic metric whose derivative along the shifted dynamics is negative. This is the stability-based formulation of [ParkerGoluskin2025LE](@citet). The setup callback supplies the fibre, the metric ansatz and the base domain.

```@example shifted
using AuxiliaryFunctions, JuMP, Clarabel

function setup(m)
    x = state!(m, PolyDynamics(x -> [-x[1], -2x[2], -4x[3]], 3))
    w = fibre!(m, Compound(x, 2))
    return (w = w, U = Homogeneous(w, 2), on = FreeSet())
end

result = shifted_spectrum_bound(setup; optimizer = Clarabel.Optimizer,
    lo = -4, hi = -2, cap = 2, configure = set_silent)
@assert result.feasible # hide
@assert isapprox(result.bound, -3; atol = 0.01) # hide
round(result.bound; digits = 2)
```

For a single shift use [`shifted_feasibility`](@ref). For a sequence of shifts, [`shifted_workspace`](@ref) and [`shifted_feasibility!`](@ref) reuse a compiled model.
[`certificate_check`](@ref) reports numerical residuals on the emitted rows and Gram eigenvalues for the returned model.
