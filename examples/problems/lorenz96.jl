# P2: Lorenz-96 (main large-n benchmark).
include(joinpath(@__DIR__, "common.jl"))

"""
    lorenz96(; n = 8, degree = 2, F = 8, observable = :energy)

ẋ_i = (x_{i+1} − x_{i−2}) x_{i−1} − x_i + F (indices mod n). Upper bound on the
mean of Φ = (1/2n) Σ x_i² (`:energy`, energy per site), Φ = x₁² (`:x1sq`) or
Φ = (1/n) Σ (x_i − x_{i−1})² (`:diffsq`, mean squared nearest-neighbour difference; cyclic symmetric).
V of degree `degree` (2 or 4), global SOS on ℝⁿ.
"""
function lorenz96(; n = 8, degree = 2, F = 8, observable = :energy)
    n >= 4 || error("n ≥ 4")
    c = fill(F, n)
    L = [(i, i, -1) for i in 1:n]
    B = Tuple{Int,Int,Int,Int}[]
    for i in 1:n
        ip, im1, im2 = mod1(i + 1, n), mod1(i - 1, n), mod1(i - 2, n)
        push!(B, (i, min(ip, im1), max(ip, im1), 1))
        push!(B, (i, min(im2, im1), max(im2, im1), -1))
    end
    dyn = canon_quadratic((form = :quadratic, n = n, c = c, L = L, B = B))
    Φ = observable == :energy ? sumsq(1:n; c = 1 // (2n)) :
        observable == :x1sq ? canon([[1, 1] => 1]) :
        observable == :diffsq ? canon(vcat([[i, i] => 2 // n for i in 1:n],
                                           [sort([i, mod1(i - 1, n)]) => -2 // n for i in 1:n])) :
        error("observable")
    shift = (name = "cyclic shift x_i -> x_{i+1}", perm = [mod1(i + 1, n) for i in 1:n], sign = ones(Int, n))
    syms = observable in (:energy, :diffsq) ? [shift] : []
    ref = []
    if observable == :energy
        # ⟨Σx²⟩ = F⟨Σx⟩ ≤ F√(n⟨Σx²⟩) ⇒ ⟨Φ⟩ ≤ F²/2 from V = E alone.
        push!(ref, (value = F^2 // 2, kind = :sharp,
                    source = "Equilibrium x_i = F saturates the energy-balance bound from Cauchy–Schwarz"))
        F == 8 && n in (8, 40) && push!(ref, (value = n == 8 ? 9.55 : 9.37, kind = :estimate,
                    source = "Time average on the attractor from DNS at F=8, n=$n, t∈[50,500]"))
    end
    make_problem(; name = "lorenz96", kind = :time_average, params = (; n, degree, F, observable),
        n, dynamics = dyn, observable = Φ, direction = :upper,
        sets = (Ω = (ineq = [], eq = []),), degree,
        conserved = [(name = "E=Σx²/2", poly = sumsq(1:n; c = 1 // 2), by = :quadratic)],
        symmetries = syms, reference = ref,
        notes = "Cyclic group Z_n (shift) is exact for :energy; the generator listed is the unit shift. " *
                "No reflection symmetry. For :energy the uniform equilibrium x_i = F attains the upper bound F²/2.")
end
