# Unit tests: invariant sub-bundles of compound fibres (conserved 2-forms, the
# symplectic primitive subspace), the shifted-spectrum (Lyapunov metric) bound
# by bisection, and the a posteriori certificate check.
using Test, AuxiliaryFunctions, JuMP, MosekTools, LinearAlgebra
const AF = AuxiliaryFunctions
const QQ = AF.QQ

# 2-dof Hamiltonian H = ½|p|² + ½q1² + q2² + q1²q2² + q1³/3 + (q1⁴ + q2⁴)/20 (confining),
# x = (q1, q2, p1, p2)
ham2_dyn() = PolyDynamics(4) do x
    q1, q2, p1, p2 = x
    [p1, p2, -(q1 + 2 * q1 * q2^2 + q1^2 + q1^3 / 5), -(2 * q2 + 2 * q1^2 * q2 + q2^3 / 5)]
end

@testset "conserved 2-forms of the tangent cocycle" begin
    m = AuxModel()
    x = state!(m, ham2_dyn())
    Ωs = conserved_two_forms(m, x)
    @test length(Ωs) == 1
    Ω = Ωs[1]
    J = [0 0 1 0; 0 0 0 1; -1 0 0 0; 0 -1 0 0]
    @test Ω == J || Ω == -J || rank(Float64.(hcat(vec(Ω), vec(J)))) == 1
    # Lorenz: dissipative, no conserved 2-form
    m2 = AuxModel()
    y = state!(m2, PolyDynamics(3) do x
        [10 * (x[2] - x[1]), x[1] * (28 - x[3]) - x[2], x[1] * x[2] - 8 // 3 * x[3]]
    end)
    @test isempty(conserved_two_forms(m2, y))
end

@testset "primitive sub-bundle: dimensions and exact invariance" begin
    J6 = [zeros(Int, 3, 3) Matrix(1I, 3, 3); -Matrix(1I, 3, 3) zeros(Int, 3, 3)]
    @test size(primitive_subbundle(J6, 1)) == (6, 6)
    @test size(primitive_subbundle(J6, 2)) == (15, 14)
    @test size(primitive_subbundle(J6, 3)) == (20, 14)
    J4 = [0 0 1 0; 0 0 0 1; -1 0 0 0; 0 -1 0 0]
    @test size(primitive_subbundle(J4, 2)) == (6, 5)
    # invariance is verified exactly when the fibre is declared
    m = AuxModel()
    x = state!(m, ham2_dyn())
    w = fibre!(m, Subbundle(Compound(x, 2), primitive_subbundle(J4, 2)))
    @test length(w) == 5
    s = w.spec
    @test size(s.A) == (5, 5)
    # a non-invariant subspace is rejected
    m2 = AuxModel()
    x2 = state!(m2, ham2_dyn())
    @test_throws ArgumentError fibre!(m2, Subbundle(Compound(x2, 2), reshape(QQ[1, 0, 0, 0, 0, 0], 6, 1)))
    # restricted growth: trace identity on the full compound is lost, but the restricted
    # generator must equal W⁺ A W at a random point
    m3 = AuxModel()
    x3 = state!(m3, ham2_dyn())
    z3 = fibre!(m3, Compound(x3, 2))
    pt = QQ[1 // 3, -2 // 5, 3 // 7, 1 // 2]
    Afull = [AF.evaluate(a, pt) for a in z3.spec.A]
    Ared = [AF.evaluate(a, pt) for a in s.A]
    Wn = AF.subbundle_basis(primitive_subbundle(J4, 2))
    @test Afull * Wn == Wn * Ared
end


lin_setup(k) = m -> begin
    x = state!(m, PolyDynamics(3) do y
        [y[1], -2 * y[2], -3 * y[3]]
    end)
    w = fibre!(m, Compound(x, k))
    (w = w, U = Homogeneous(w, 2), on = FreeSet())
end

@testset "shifted spectrum: linear system" begin
    # ẋ = diag(1, −2, −3) x: M1 = 1, M2 = −1 (constant metric is exact)
    for (k, val) in ((1, 1.0), (2, -1.0))
        r = shifted_spectrum_bound(lin_setup(k); optimizer = Mosek.Optimizer, lo = -5.0, hi = 5.0, atol = 1e-4)
        @test r.feasible
        @test val - 1e-6 <= r.bound <= val + 2e-4
        chk = certificate_check(r.model)
        @test all(c -> c.max_residual < 1e-6, chk)
        @test all(c -> c.min_eig > -1e-7, chk)
    end
end

@testset "shifted spectrum: linear Hamiltonian, primitive sub-bundle" begin
    # H = (p1² − q1²)/2 + (p2² + q2²)/2: spectrum {1, 0, 0, −1}; M1 = M2 = 1
    for (k, prim) in ((1, false), (2, false), (2, true))
        setup = m -> begin
            x = state!(m, PolyDynamics(4) do y
                [y[3], y[4], y[1], -y[2]]
            end)
            # decoupled: both dq_i∧dp_i are conserved; use their sum (the symplectic form)
            Ω = conserved_two_forms(m, x)
            J4 = [0 0 1 0; 0 0 0 1; -1 0 0 0; 0 -1 0 0]
            @test length(Ω) == 2 && rank(Float64.(hcat(vec.(Ω)..., vec(J4)))) == 2
            w = prim ? fibre!(m, Subbundle(Compound(x, k), primitive_subbundle(J4, k))) : fibre!(m, Compound(x, k))
            @test length(w) == (prim ? 5 : binomial(4, k))
            (w = w, U = Homogeneous(w, 2), on = FreeSet())
        end
        r = shifted_spectrum_bound(setup; optimizer = Mosek.Optimizer, lo = -3.0, hi = 5.0, atol = 1e-4, cap = 1e3)
        @test r.feasible
        @test 1 - 1e-6 <= r.bound <= 1 + 1e-3
    end
end

@testset "shifted spectrum: nonlinear Hamiltonian on an energy surface" begin
    # ham2 on H = 1: bounds valid for every metric degree, improving with the degree
    H = m -> begin
        q1, q2, p1, p2 = [AF.AuxVar(i, "") for i in 1:4]
        (p1^2 + p2^2) / 2 + q1^2 / 2 + q2^2 + q1^2 * q2^2 + q1^3 / 3 + (q1^4 + q2^4) / 20
    end
    bounds = Float64[]
    for d in (0, 2)
        setup = m -> begin
            x = state!(m, ham2_dyn())
            # automatic state scaling makes MOSEK stall here (SLOW_PROGRESS); keep unit scales
            set_passes!(m, AbstractPass[CheckSymmetry(), Homogenise(), IdealReduce(), Cancellation(), GramBasis(),
                                        SymmetryBlocks(), SignBlocks(), Scaling(scales = zeros(Int, 8))])
            w = fibre!(m, Tangent(x))
            (w = w, U = Poly(x; deg = 0:d) ⊗ Homogeneous(w, 2), on = BasicSet(; eqs = [H(m) - 1]), xdegree = d + 4)
        end
        r = shifted_spectrum_bound(setup; optimizer = Mosek.Optimizer, lo = 0.0, hi = 4.0, atol = 1e-3, rtol = 1e-2)
        @test r.feasible
        chk = certificate_check(r.model)
        @test all(c -> c.max_residual < 1e-4, chk)
        @test all(h -> h.status == MOI.OPTIMAL, r.history)
        push!(bounds, r.bound)
    end
    @test bounds[2] < bounds[1]
end

@testset "shifted workspace updates across zero without recompiling" begin
    calls = Ref(0)
    setup = m -> (calls[] += 1; lin_setup(2)(m))
    ws = shifted_workspace(setup; optimizer = Mosek.Optimizer, cap = 10)
    c = compiled(ws.model)
    for beta in (-1.5, 0.0, -0.75, -1.5)
        r = shifted_feasibility!(ws, beta)
        ref = shifted_feasibility(lin_setup(2), beta; optimizer = Mosek.Optimizer, cap = 10)
        @test r.solved && ref.solved
        @test isapprox(r.margin, ref.margin; atol = 1e-6)
        @test compiled(r.model) === c
        @test all(x -> x.max_residual < 1e-7 && x.min_eig > -1e-7, certificate_check(r.model))
    end
    @test calls[] == 1
    # Rescaling replaces the reduced variables. The β link must constrain the
    # new variables both on the retry solve and on subsequent in-place updates.
    old_link = ws.model.ext[:shifted_parameter_link].row.constraint
    AF.relower!(ws.model, ones(Int, c.ir.nvars))
    @test !is_valid(ws.model, old_link)
    optimize!(ws.model)
    @test value(ws.s) ≈ -1 atol = 1e-6
    r = shifted_feasibility!(ws, -0.75)
    ref = shifted_feasibility(lin_setup(2), -0.75; optimizer = Mosek.Optimizer, cap = 10)
    @test r.solved && ref.solved
    @test r.margin ≈ ref.margin atol = 1e-6
    @test only(filter(x -> x.name == "beta link", certificate_check(ws.model))).max_residual < 1e-7
    @test calls[] == 1
    calls[] = 0
    r = shifted_spectrum_bound(setup; optimizer = Mosek.Optimizer, lo = -3, hi = 2)
    @test calls[] == 1
    @test r.feasible && -1.000001 <= r.bound <= -0.999
    @test all(x -> x.max_residual < 1e-7, certificate_check(r.model))
end

# ------------------------------------------------------------------ parametric conditions (compile once, rescale rows)
"Damped oscillator; metric V ⪰ |x|², decay −Lie(V) − θV ≥ 0 (parametric in θ), min cap B."
function decay_model(θ; parametric::Bool)
    m = AuxModel(Mosek.Optimizer)
    JuMP.set_silent(m)
    x = state!(m, PolyDynamics(2) do y
        [y[2], -y[1] - y[2] / 2]
    end)
    set_passes!(m, AbstractPass[CheckSymmetry(), Homogenise(), IdealReduce(), Cancellation(), GramBasis(),
                                SymmetryBlocks(), SignBlocks(), Scaling(scales = zeros(Int, 2))])
    V = auxfunction!(m, :V, Poly(x; deg = 2:2))
    @variable(m, B)
    r2 = x[1]^2 + x[2]^2
    condition!(m, V - r2 >= 0; name = "metric")
    condition!(m, B * r2 - V >= 0; name = "cap")
    if parametric
        c = condition!(m, -Lie(V) >= 0; name = "decay", parametric = -V, parameter = θ)
    else
        c = condition!(m, -Lie(V) - AF.exact(θ) * V >= 0; name = "decay")
    end
    @objective(m, Min, B)
    return m, B, c
end

@testset "parametric condition: in-place parameter update" begin
    θs = (0.25, 0.375, 0.125, 0.4375)
    m, B, c = decay_model(θs[1]; parametric = true)
    for (i, θ) in enumerate(θs)
        if i > 1
            set_condition_parameter!(m, c, θ)
        end
        @test condition_parameter(m, "decay") == AF.exact(θ)
        optimize!(m)
        @test termination_status(m) == MOI.OPTIMAL
        m2, B2, _ = decay_model(θ; parametric = false)
        optimize!(m2)
        @test isapprox(value(B), value(B2); rtol = 1e-6)
        @test all(ch -> ch.max_residual < 1e-7, certificate_check(m))
        @test stats(m).n_rows == stats(m2).n_rows
    end
    # an infeasible θ (decay faster than the slowest mode, rate 1/4 per unit amplitude: θ > 1/2) and back
    set_condition_parameter!(m, "decay", 0.75)
    optimize!(m)
    @test termination_status(m) != MOI.OPTIMAL
    set_condition_parameter!(m, "decay", 0.25)
    optimize!(m)
    m2, B2, _ = decay_model(0.25; parametric = false)
    optimize!(m2)
    @test isapprox(value(B), value(B2); rtol = 1e-6)
    # before compilation the parameter is just stored
    m3, _, _ = decay_model(0.25; parametric = true)
    set_condition_parameter!(m3, "decay", 0.5)
    @test condition_parameter(m3, "decay") == 1 // 2
    @test_throws ArgumentError set_condition_parameter!(m3, "metric", 0.5)
end

@testset "parametric shifted workspace keeps the current parameter when re-lowered" begin
    ws = shifted_workspace(lin_setup(2); optimizer = Mosek.Optimizer, cap = 10, parametric = true)
    m = ws.model
    shifted_feasibility!(ws, -1.5)
    old = compiled(m).conditions[3].constraint
    AF.relower!(m, ones(Int, compiled(m).ir.nvars))
    @test !is_valid(m, old)
    @test condition_parameter(m, "shifted") == -3//2
    optimize!(m)
    @test value(ws.s) ≈ -1 atol = 1e-6
    for β in (0, -0.75, -1.5)
        r = shifted_resolve!(m, β)
        ref = shifted_feasibility(lin_setup(2), β; optimizer = Mosek.Optimizer, cap = 10)
        @test r.solved && ref.solved
        @test r.margin ≈ ref.margin atol = 1e-6
        @test all(c -> c.max_residual < 1e-7, certificate_check(m))
    end
end

@testset "parametric only rows and constants can cross zero" begin
    m = AuxModel(Mosek.Optimizer)
    JuMP.set_silent(m)
    @variable(m, a)
    @variable(m, b)
    fixed = condition!(m, AF.affine(a) - 4 == 0)
    moving = condition!(m, AF.affine(a) - b - 3 == 0; parametric = b - 2)
    @objective(m, Min, b)
    c = compile!(m)
    for (θ, expected) in ((0, 1.0), (1//2, 0.0), (2, 3.0))
        set_condition_parameter!(m, moving, θ)
        optimize!(m)
        @test termination_status(m) == MOI.OPTIMAL
        @test compiled(m) === c
        @test value(b) ≈ expected atol = 1e-7
        @test dropped_rows_ok(m)
        @test check_certificate(m).resid_inf < 1e-7
    end
    set_condition_parameter!(m, moving, 1)
    optimize!(m)
    @test termination_status(m) == MOI.INFEASIBLE
    @test_throws ArgumentError set_condition_parameter!(m, fixed, 0)
    @test_throws ArgumentError set_condition_parameter!(m, moving, Inf)
end

@testset "shifted spectrum: cached bisection equals uncached" begin
    for (k, val) in ((1, 1.0), (2, -1.0))
        rc = shifted_spectrum_bound(lin_setup(k); optimizer = Mosek.Optimizer, lo = -5.0, hi = 5.0, atol = 1e-4, cache = true)
        ru = shifted_spectrum_bound(lin_setup(k); optimizer = Mosek.Optimizer, lo = -5.0, hi = 5.0, atol = 1e-4, cache = false)
        @test rc.feasible && ru.feasible
        @test abs(rc.bound - ru.bound) <= 1e-5
        @test val - 1e-6 <= rc.bound <= val + 2e-4
        @test count(h -> h.cached, rc.history) >= 1
        @test count(h -> h.cached, ru.history) == length(ru.history) - 1
        @test all(c -> c.max_residual < 1e-6, certificate_check(rc.model))
    end
    # nonlinear Hamiltonian on an energy surface (ideal reduction, Putinar bases, cancellation)
    H = m -> begin
        q1, q2, p1, p2 = [AF.AuxVar(i, "") for i in 1:4]
        (p1^2 + p2^2) / 2 + q1^2 / 2 + q2^2 + q1^2 * q2^2 + q1^3 / 3 + (q1^4 + q2^4) / 20
    end
    setup = m -> begin
        x = state!(m, ham2_dyn())
        set_passes!(m, AbstractPass[CheckSymmetry(), Homogenise(), IdealReduce(), Cancellation(), GramBasis(),
                                    SymmetryBlocks(), SignBlocks(), Scaling(scales = zeros(Int, 8))])
        w = fibre!(m, Tangent(x))
        (w = w, U = Poly(x; deg = 0:2) ⊗ Homogeneous(w, 2), on = BasicSet(; eqs = [H(m) - 1]), xdegree = 6)
    end
    rc = shifted_spectrum_bound(setup; optimizer = Mosek.Optimizer, lo = 0.0, hi = 4.0, atol = 1e-3, rtol = 1e-2, cache = true)
    ru = shifted_spectrum_bound(setup; optimizer = Mosek.Optimizer, lo = 0.0, hi = 4.0, atol = 1e-3, rtol = 1e-2, cache = false)
    @test rc.feasible && ru.feasible
    @test abs(rc.bound - ru.bound) <= 1e-4
    @test count(h -> h.cached, rc.history) >= 1
    @test all(c -> c.max_residual < 1e-4, certificate_check(rc.model))
end

@testset "parametric support on orbit representatives" begin
    m = AuxModel(Mosek.Optimizer)
    JuMP.set_silent(m)
    x = state!(m, PolyDynamics(2) do y
        [zero(y[1]), zero(y[2])]
    end)
    symmetry!(m, SignedPerm([2, 1], [1, 1]))
    @variable(m, B)
    r2 = x[1]^2 + x[2]^2
    c = condition!(m, AF.affine(B) >= 0; parametric = -r2, on = BasicSet(1 - r2))
    @objective(m, Min, B)
    cp = compile!(m)
    @test cp.ir.conditions[1].info[:orbit_rows]
    for θ in (0, 0.5, 1)
        set_condition_parameter!(m, c, θ)
        optimize!(m)
        @test termination_status(m) == MOI.OPTIMAL
        @test value(B) ≈ θ atol = 1e-7
    end
end
