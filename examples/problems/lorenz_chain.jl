# P10: a chain of diffusively coupled Lorenz-63 units (locally coupled network ODE, no symmetry).
include(joinpath(@__DIR__, "common.jl"))

"""
    lorenz_chain(; n = 4, degree = 2, observable = :z1, κ = 1, σ = 10, β = 8//3, vlocal = false)

`n` Lorenz-63 units (x_i, y_i, z_i) = variables 3i−2, 3i−1, 3i, coupled through x along an
open chain:

    ẋ_i = σ(y_i − x_i) + κ Σ_{j = i±1} (x_j − x_i) + a_i
    ẏ_i = ρ_i x_i − y_i − x_i z_i,     ż_i = x_i y_i − β z_i

with ρ_i = 26 + 2·(i mod 3) and a_1 = 1, a_i = 0 otherwise. The constant a_1 breaks the
sign symmetry (x, y, z) → (−x, −y, z) and the unequal ρ_i break the chain reflection, so
the problem has no symmetry at all; its structure is only *local*. Upper bound on ⟨Φ⟩,
Φ = z₁ (`:z1`) or x₁² (`:x1sq`), with V of degree `degree` (global SOS on ℝ^{3n}).
`vlocal = true` restricts the ansatz of V (degrees 1..degree) to monomials whose variables lie
in two neighbouring units (a modelling restriction: valid, possibly weaker bounds).
"""
function lorenz_chain(; n = 4, degree = 2, observable = :z1, κ = 1, σ = 10, β = 8 // 3, vlocal = false)
    n >= 2 || error("n ≥ 2")
    X(i) = 3i - 2; Y(i) = 3i - 1; Z(i) = 3i
    f = Vector{Any}(undef, 3n)
    for i in 1:n
        ρ = 26 + 2 * mod(i, 3)
        fx = Pair{Vector{Int},Any}[[Y(i)] => σ, [X(i)] => -σ]
        for j in (i - 1, i + 1)
            1 <= j <= n || continue
            push!(fx, [X(j)] => κ, [X(i)] => -κ)
        end
        i == 1 && push!(fx, Int[] => 1)
        f[X(i)] = canon(fx)
        f[Y(i)] = canon([[X(i)] => ρ, [Y(i)] => -1, [X(i), Z(i)] => -1])
        f[Z(i)] = canon([[X(i), Y(i)] => 1, [Z(i)] => -β])
    end
    dyn = (form = :terms, n = 3n, f = f)
    ansatz = (;)
    if vlocal
        V = Set{Vector{Int}}()
        for i in 1:max(n - 1, 1)
            idx = collect(3i-2:min(3i + 3, 3n))
            union!(V, monomial_list(idx, 1:degree))
        end
        ansatz = (V = sort!(collect(V)),)
    end
    Φ = observable == :z1 ? pvar(3) : observable == :x1sq ? canon([[1, 1] => 1]) : error("observable")
    make_problem(; name = "lorenz_chain", kind = :time_average,
        params = (; n, degree, observable, κ, σ, β, vlocal), n = 3n, ansatz,
        varnames = vec(["$(s)$i" for s in ("x", "y", "z"), i in 1:n]),
        dynamics = dyn, observable = Φ, direction = :upper,
        sets = (Ω = (ineq = [], eq = []),), degree,
        symmetries = [], reference = [],
        notes = "Open chain of Lorenz units coupled through x (κ = $κ); ρ_i = 26 + 2(i mod 3), a_1 = 1: " *
                "no sign or permutation symmetry. Locally coupled control for term/chordal sparsity.")
end
