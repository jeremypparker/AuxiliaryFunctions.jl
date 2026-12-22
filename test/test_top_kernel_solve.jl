using Test
include(joinpath(@__DIR__, "..", "examples", "auxfn", "common_aux.jl"))
for name in ("lorenz_mean", "lorenz96", "ks_galerkin", "kolmogorov")
    include(joinpath(@__DIR__, "..", "examples", "problems", name * ".jl"))
end

function top_average(P, active; symmetries = true, chordal = false)
    m = AuxModel(MosekTools.Optimizer; top_kernel = active)
    set_silent(m)
    set_attribute(m, "MSK_IPAR_NUM_THREADS", 1)
    x = state!(m, aux_dynamics(P))
    symmetries && declare_symmetries!(m, P)
    chordal && set_passes!(m, with_term_sparsity(nothing, (; ts = :chordal)))
    V = auxfunction!(m, :V, Poly(x; deg = 1:P.degree))
    @variable(m, b)
    expr = b - to_known(P.observable) - Lie(V)
    condition!(m, (P.direction == :upper ? expr : -expr) >= 0; on = aux_set(P.sets.Ω))
    set_objective(m, P.direction == :upper ? MOI.MIN_SENSE : MOI.MAX_SENSE, b)
    optimize!(m)
    return m, b, V
end

@testset "top kernel preserves numerical bounds" begin
    for (P, sym, chordal) in (
        (lorenz_mean(; degree = 2, observable = :x2), true, false),
        (lorenz_mean(; degree = 4), true, false),
        (lorenz96(; n = 6, degree = 4, observable = :x1sq), false, false),
        (lorenz96(; n = 9, observable = :x1sq), false, true),
        (lorenz96(; n = 10), true, false),
        (ks_galerkin(; N = 6, degree = 4), true, false),
        (kolmogorov(; kx = 1, ky = 4), false, false),
        (kolmogorov(; kx = 1, ky = 4), true, false))
        m0, b0, _ = top_average(P, false; symmetries = sym, chordal)
        m, b, V = top_average(P, true; symmetries = sym, chordal)
        @test aux_solved_ok(m0) && aux_solved_ok(m)
        @test value(b) ≈ value(b0) rtol = 2e-6 atol = 1e-7
        @test stats(m).top_kernel.status == :certified
        @test stats(m).top_kernel.before == stats(m0).n_decisions
        @test stats(m).n_decisions < stats(m0).n_decisions
        @test occursin("TopKernel", sprint(report, m))
        @test all(isfinite, values(coefficients(value(V))))
    end
end

@testset "top kernel with sphere homogenisation and bounded domains" begin
    for domain in (:sphere, :ball)
        bounds = Float64[]
        for active in (false, true)
            m = AuxModel(MosekTools.Optimizer; top_kernel = active)
            set_silent(m)
            x = state!(m, PolyDynamics(2) do y
                [-y[1] + y[2]^2, -y[2]]
            end)
            z = fibre!(m, Compound(x, 1); domain = ProjectiveSphere())
            V = auxfunction!(m, :V, Poly(x; deg = 1:2))
            @variable(m, b)
            s = domain == :sphere ? FreeSet() × fibre_domain(z) : Ball(x, 2)
            condition!(m, b - x[1] - Lie(V) >= 0; on = s)
            @objective(m, Min, b)
            optimize!(m)
            @test aux_solved_ok(m)
            @test stats(m).top_kernel.status == (!active ? :disabled : domain == :sphere ? :certified : :skipped)
            @test haskey(only(compiled(m).ir.conditions).info, :homogeneous) == (domain == :sphere)
            push!(bounds, value(b))
        end
        @test bounds[1] ≈ bounds[2] atol = 1e-6
    end
end
