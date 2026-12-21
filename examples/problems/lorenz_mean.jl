# P1: Lorenz time averages (small-n sanity anchor).
include(joinpath(@__DIR__, "common.jl"))

"""
    lorenz_mean(; degree = 2, observable = :z, σ = 10, ρ = 28, β = 8//3)

Upper bound on the mean of Φ ∈ {:z, :x2, :z2} along Lorenz trajectories with a
polynomial V of degree `degree` (even, 2..8). Global SOS on ℝ³ (no domain).
"""
function lorenz_mean(; degree = 2, observable = :z, σ = 10, ρ = 28, β = 8 // 3)
    f = [canon([[2] => σ, [1] => -σ]),
         canon([[1] => ρ, [2] => -1, [1, 3] => -1]),
         canon([[1, 2] => 1, [3] => -β])]
    dyn = (form = :terms, n = 3, f = f)
    Φ = observable == :z ? pvar(3) : observable == :x2 ? canon([[1, 1] => 1]) :
        observable == :z2 ? canon([[3, 3] => 1]) : error("observable")
    ref = []
    if σ <= 0 || β <= 0
        push!(ref, (value = 0, kind = :attained, source = "Equilibrium at the origin"))
    elseif ρ <= 1
        push!(ref, (value = 0, kind = :sharp, source = "Globally attracting origin for σ, β > 0 and ρ ≤ 1"))
    elseif observable == :z
        push!(ref, (value = ρ - 1, kind = :sharp, source = "The nonzero equilibria attain Malkus's bound (Goluskin, arXiv:1610.05335 §5.3)"))
        (σ, ρ, β) == (10, 28, 8 // 3) &&
            push!(ref, (value = 23.55, kind = :estimate, source = "Time average on the chaotic attractor from DNS"))
    elseif observable == :z2
        push!(ref, (value = (ρ - 1)^2, kind = :sharp, source = "The nonzero equilibria attain Knobloch's bound (Goluskin, arXiv:1610.05335 §5.3)"))
    elseif observable == :x2
        push!(ref, (value = β * (ρ - 1), kind = :sharp, source = "⟨x²⟩=⟨xy⟩=β⟨z⟩ ≤ β(ρ−1) (degree-2 identities)"))
    end
    make_problem(; name = "lorenz_mean", kind = :time_average,
        params = (; degree, observable, σ, ρ, β), n = 3, varnames = ["x", "y", "z"],
        dynamics = dyn, observable = Φ, direction = :upper,
        sets = (Ω = (ineq = [], eq = []),), degree,
        conserved = [(name = "x²+y²+z²", poly = sumsq(1:3), by = :quadratic)],
        symmetries = [(name = "(x,y,z)->(-x,-y,z)", perm = [1, 2, 3], sign = [-1, -1, 1])],
        reference = ref,
        notes = "σ=$σ ρ=$ρ β=$β. Global SOS (no Ω).")
end
