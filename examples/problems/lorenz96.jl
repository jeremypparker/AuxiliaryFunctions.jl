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
        push!(ref, (value = F^2 // 2, kind = :bound, source = "V=E plus Cauchy–Schwarz (analytic)"))
        F == 8 && push!(ref, (value = 9.37, kind = :estimate, source = "DNS F=8, n=40, t∈[50,500] (n=8: 9.55); attractor value, far below the sharp bound 32"))
    end
    make_problem(; name = "lorenz96", kind = :time_average, params = (; n, degree, F, observable),
        n, dynamics = dyn, observable = Φ, direction = :upper,
        sets = (Ω = (ineq = [], eq = []),), degree,
        conserved = [(name = "E=Σx²/2", poly = sumsq(1:n; c = 1 // 2), by = :quadratic)],
        symmetries = syms, reference = ref,
        notes = "Cyclic group Z_n (shift) is exact for :energy; the generator listed is the unit shift. " *
                "No reflection symmetry. The uniform state x_i = F is an equilibrium with Φ = F²/2, so the " *
                "sharp bound over all invariant measures is ≥ F²/2 = 32 for :energy — no SOS bound can go below it.")
end
