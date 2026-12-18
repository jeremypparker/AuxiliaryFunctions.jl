using Test, AuxiliaryFunctions, JuMP, MosekTools, LinearAlgebra

@testset "trace threshold and metric alternation" begin
    setup = m -> begin
        x = state!(m, PolyDynamics(3) do y
            [y[1], -2y[2], -3y[3]]
        end)
        (w = fibre!(m, Tangent(x)), Z = Poly(x; deg = 0),
         tau = Poly(x; deg = 0), on = FreeSet())
    end
    P = [2 0 0; 0 1 0; 0 0 1]
    for (k, target) in ((1, 1.0), (2, -1.0), (3, -4.0))
        r = trace_threshold_bound(setup, k, P; optimizer = Mosek.Optimizer)
        @test r.solved
        @test isapprox(r.bound, target; atol = 1e-6)
        @test all(c -> c.max_residual < 1e-7 && c.min_eig >= -1e-7, r.check)
        step = trace_threshold_bound(setup, k, r.metric; optimizer = Mosek.Optimizer,
            metric_ansatz = Poly(AuxiliaryFunctions.AuxVar[]; deg = 0), frozen = (Z = r.Z, tau = r.tau))
        @test step.solved && isapprox(step.bound, target; atol = 1e-6)
    end
    @test_throws ArgumentError trace_threshold_bound(setup, 4, P; optimizer = Mosek.Optimizer)
end

@testset "trace threshold scalar coboundary on an invariant circle" begin
    # Rotation in the first two coordinates, with transverse growth 2 + x1.
    # On the circle the instantaneous maximum is 3 and its orbit average is 2.
    function setup(coboundary)
        return m -> begin
            x = state!(m, PolyDynamics(3) do y
                [-y[2], y[1], (2 + y[1]) * y[3]]
            end)
            w = fibre!(m, Tangent(x))
            on = BasicSet(; eqs = [x[1]^2 + x[2]^2 - 1, x[3]])
            (w = w, Z = Poly(x[1:2]; deg = 0:1), tau = Poly(x[1:2]; deg = 0:1),
             v = coboundary ? Span(x[2]) : nothing, on = on, xdegree = 2)
        end
    end
    for (coboundary, target) in ((false, 3.0), (true, 2.0))
        r = trace_threshold_bound(setup(coboundary), 1, Matrix(1I, 3, 3); optimizer = Mosek.Optimizer)
        @test r.solved
        @test isapprox(r.bound, target; atol = 1e-6)
        @test all(c -> c.max_residual < 1e-7 && c.min_eig >= -1e-7, r.check)
    end
    AF = AuxiliaryFunctions
    factor = AF.polynomial([(1, Int[]), (1, [3, 3])])
    metric = [i == j ? factor : AF.KnownPoly(0) for i in 1:3, j in 1:3]
    make_model = m -> begin
        spec = setup(true)(m)
        set_passes!(m, AbstractPass[CheckSymmetry(), IdealReduce(), GramBasis(), SignBlocks()])
        merge(spec, (xdegree = 4, metric_on = FreeSet(), metric_xdegree = 2))
    end
    r = trace_threshold_bound(make_model, 1, metric; optimizer = Mosek.Optimizer,
                              reference = Matrix(1I, 3, 3), target = 2.01)
    @test r.solved
    @test isapprox(r.bound, 2.01; atol = 1e-6)
    @test any(c -> c.name == "metric", r.check)
    @test all(c -> c.max_residual < 1e-6 && c.min_eig >= -1e-7, r.check)
end
