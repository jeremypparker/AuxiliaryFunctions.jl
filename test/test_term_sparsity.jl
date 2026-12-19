# TermSparsity (TSSOS-style term sparsity): graph utilities, the support iteration
# with unknown polynomials, exactness of the stabilised block closure, composition
# with the other passes, lowering and check_certificate on overlapping cliques.
using Test, AuxiliaryFunctions, JuMP, LinearAlgebra, SparseArrays, Random
import MosekTools
const AF = AuxiliaryFunctions
include(joinpath(@__DIR__, "..", "examples", "auxfn", "common_aux.jl"))
include(joinpath(@__DIR__, "..", "examples", "problems", "lorenz96.jl"))
include(joinpath(@__DIR__, "..", "examples", "problems", "lorenz_mean.jl"))

qmosek() = optimizer_with_attributes(MosekTools.Optimizer, "QUIET" => true, "MSK_IPAR_NUM_THREADS" => 2)
ts_passes(; kw...) = AbstractPass[CheckSymmetry(), Homogenise(), IdealReduce(), Cancellation(), GramBasis(), SymmetryBlocks(),
    SignBlocks(), TermSparsity(; kw...), Scaling(), ForcedZeros(), ParamFaces()]
const TP = (threads = 2, time_limit = 120.0)

adjacency(n, edges) = (adj = [Int[] for _ in 1:n]; for (a, b) in edges; push!(adj[a], b); push!(adj[b], a); end; adj)

"Chordality by repeated removal of simplicial vertices."
function ischordal(n, E::Set{Tuple{Int,Int}})
    has(a, b) = (min(a, b), max(a, b)) in E
    alive = Set(1:n)
    while !isempty(alive)
        found = false
        for v in alive
            N = [u for u in alive if u != v && has(u, v)]
            if all(has(a, b) for a in N for b in N if a < b)
                delete!(alive, v); found = true; break
            end
        end
        found || return false
    end
    return true
end

@testset "term sparsity: connected components" begin
    adj = adjacency(7, [(1, 2), (2, 3), (4, 5), (6, 6)])
    @test AF.ts_components(7, adj) == [[1, 2, 3], [4, 5], [6], [7]]
end

@testset "term sparsity: approximately minimal chordal extension" begin
    # a 5-cycle needs two chords: three triangles
    cl = AF.chordal_cliques(5, adjacency(5, [(1, 2), (2, 3), (3, 4), (4, 5), (5, 1)]))
    @test length(cl) == 3 && all(c -> length(c) == 3, cl)
    # trees are chordal: the cliques are the edges
    cl = AF.chordal_cliques(5, adjacency(5, [(1, 2), (2, 3), (2, 4), (4, 5)]))
    @test sort(cl) == [[1, 2], [2, 3], [2, 4], [4, 5]]
    @test AF.chordal_cliques(4, adjacency(4, [(a, b) for a in 1:4 for b in a+1:4])) == [[1, 2, 3, 4]]
    @test sort(AF.chordal_cliques(3, adjacency(3, Tuple{Int,Int}[]))) == [[1], [2], [3]]
    rng = MersenneTwister(7)
    for trial in 1:40
        n = rand(rng, 4:14)
        E = Set((a, b) for a in 1:n for b in a+1:n if rand(rng) < 0.3)
        cl = AF.chordal_cliques(n, adjacency(n, collect(E)))
        F = Set((a, b) for c in cl for a in c for b in c if a < b)
        @test E ⊆ F                                              # every edge in a clique
        @test sort(unique(reduce(vcat, cl))) == collect(1:n)     # every vertex covered
        @test ischordal(n, F)                                    # the extension is chordal
        @test !any(i != j && issubset(cl[i], cl[j]) for i in eachindex(cl) for j in eachindex(cl))   # maximal
    end
end

"A fixed polynomial f − γ ≥ 0 (max γ) on the static field in two variables."
function fixed_poly_model(f; passes)
    m = AuxModel(qmosek())
    x = state!(m, PolyDynamics(2) do y
        [0 * y[1], 0 * y[2]]
    end)
    set_passes!(m, passes)
    @variable(m, γ)
    condition!(m, f(x) - γ >= 0)
    @objective(m, Max, γ)
    return m, γ
end

@testset "term sparsity: support graph of a fixed polynomial" begin
    f(x) = x[1]^4 + x[2]^4 + x[1] * x[2] + 1
    M = AF.PackedMono{16}
    for p in (TermSparsity(steps = 1), TermSparsity(), TermSparsity(mode = :chordal))
        m, γ = fixed_poly_model(f; passes = [Cancellation(), GramBasis(), p])
        ir = compile_ir(m)
        c = ir.conditions[1]
        bases = Set(Set(b.basis) for b in c.blocks)
        if p.mode == :block
            # edges 1–x², 1–y², 1–xy (supports and squares), x–y (xy), x²–y² (x²y²): two components
            @test bases == Set([Set([AF.mono(M), AF.mono(M, 1, 1), AF.mono(M, 1, 2), AF.mono(M, 2, 2)]),
                                Set([AF.mono(M, 1), AF.mono(M, 2)])])
        end
        rec = only(r for r in ir.log if r.pass == "TermSparsity")
        @test rec.data[:lossy] == (p.mode == :chordal || !rec.data[:stable])
        optimize!(m)
        m0, γ0 = fixed_poly_model(f; passes = [Cancellation(), GramBasis()])
        optimize!(m0)
        @test value(γ) <= value(γ0) + 1e-6                     # a restriction: never better
        p.mode == :block && rec.data[:stable] && @test value(γ) ≈ value(γ0) atol = 1e-6
    end
end

"A random sparse quartic in four variables: max γ with f − γ SOS."
function random_poly_model(seed, passes)
    rng = MersenneTwister(seed)
    m = AuxModel(qmosek())
    x = state!(m, PolyDynamics(4) do y
        [0 * y[i] for i in 1:4]
    end)
    set_passes!(m, passes)
    @variable(m, γ)
    mons = [x[rand(rng, 1:4)] * x[rand(rng, 1:4)] for _ in 1:4]
    lin = [x[rand(rng, 1:4)] for _ in 1:3]
    f = sum(x[i]^4 for i in 1:4) + sum(rand(rng, -3:3) * mons[i] * lin[mod1(i, 3)] for i in 1:4) +
        sum(rand(rng, -2:2) * mons[i] for i in 1:4) + rand(rng, -2:2) * x[1] + rand(rng, -3:3) * mons[1] * mons[2]
    condition!(m, f - γ >= 0)
    @objective(m, Max, γ)
    return m, γ
end

@testset "term sparsity: random sparse polynomials (exactness, monotone steps, refines SignBlocks)" begin
    nsplit = 0
    for seed in 1:12
        vals = Float64[]
        for p in (nothing, TermSparsity(steps = 1), TermSparsity(steps = 2), TermSparsity())
            pl = AbstractPass[Cancellation(), GramBasis()]
            p === nothing || push!(pl, p)
            m, γ = random_poly_model(seed, pl)
            optimize!(m)
            push!(vals, termination_status(m) == MOI.OPTIMAL ? value(γ) : -Inf)
            if p !== nothing && p.steps === nothing
                blocks = [Set(b.basis) for b in compiled(m).ir.conditions[1].blocks]
                nsplit += length(blocks) > 1
                ms, _ = random_poly_model(seed, AbstractPass[Cancellation(), GramBasis(), SignBlocks()])
                signb = [Set(b.basis) for b in compile_ir(ms).conditions[1].blocks]
                @test all(b -> any(s -> b ⊆ s, signb), blocks)     # components refine sign classes
            end
        end
        if vals[1] == -Inf                     # not SOS for any γ: every restriction is infeasible too
            @test all(==(-Inf), vals)
            continue
        end
        tol = 1e-6 * (1 + abs(vals[1]))
        @test vals[2] <= vals[3] + tol && vals[3] <= vals[4] + tol       # monotone in steps (max γ)
        @test vals[4] <= vals[1] + tol                                   # a restriction
        @test vals[4] ≈ vals[1] atol = tol                                 # exact at stabilisation
    end
    @test nsplit > 0
end

"ẋ = −x + y², ẏ = −y, ż = −z + xz: odd in z. Upper bound on ⟨x + y²⟩ (= 0 at the origin)."
function odd_z_model(passes)
    m = AuxModel(qmosek())
    x = state!(m, PolyDynamics(3) do y
        [-y[1] + y[2]^2, -y[2], -y[3] + y[1] * y[3]]
    end)
    set_passes!(m, passes)
    V = auxfunction!(m, :V, Poly(x; deg = 1:4))
    @variable(m, B)
    condition!(m, B - x[1] - x[2]^2 - Lie(V) >= 0)
    @objective(m, Min, B)
    return m, V, B
end

@testset "term sparsity: unknown supports are restricted consistently" begin
    m, V, B = odd_z_model(ts_passes())
    optimize!(m)
    rec = only(r for r in compiled(m).ir.log if r.pass == "TermSparsity")
    @test rec.data[:stable] && !rec.data[:lossy]
    @test rec.data[:dropped] > 0                                   # odd-in-z coefficients of V never reach the support
    Vv = value(V)
    @test all(iseven(count(==(3), k)) for (k, c) in coefficients(Vv) if abs(c) > 1e-12)
    m0, _, B0 = odd_z_model(default_passes())
    optimize!(m0)
    @test value(B) ≈ value(B0) atol = 1e-5
    # without SignBlocks the stabilised closure does the splitting itself, still exactly
    nosign = AbstractPass[CheckSymmetry(), Cancellation(), GramBasis()]
    mn, _, Bn = odd_z_model([nosign; TermSparsity(); Scaling()])
    optimize!(mn)
    @test length(compiled(mn).ir.conditions[1].blocks) > 1
    md, _, Bd = odd_z_model([nosign; Scaling()])
    optimize!(md)
    @test length(compiled(md).ir.conditions[1].blocks) == 1
    @test value(Bn) ≈ value(Bd) atol = 1e-5
    # the generic treatment keeps every decision
    mg, _, Bg = odd_z_model(ts_passes(unknowns = :generic))
    optimize!(mg)
    @test only(r for r in compiled(mg).ir.log if r.pass == "TermSparsity").data[:dropped] == 0
    @test value(Bg) ≈ value(B0) atol = 1e-5
end

lossy_of(r) = occursin("LOSSY", r.notes)

@testset "term sparsity: stabilised block closure = dense bound" begin
    # Lorenz time averages (sharp values 27 and 8/3·27), L96 with ⟨x₁²⟩ (no symmetry)
    cases = [(lorenz_mean, (degree = 4, observable = :z)), (lorenz_mean, (degree = 2, observable = :x2)),
             (lorenz96, (n = 8, degree = 2, observable = :x1sq)), (lorenz96, (n = 6, degree = 4, observable = :x1sq))]
    for (prob, params) in cases
        P = prob(; params...)
        rd, _ = aux_time_average(P, merge(params, TP))
        rb, mb = aux_time_average(P, merge(params, TP); passes = ts_passes())
        @test rb.status == "OPTIMAL"
        @test !lossy_of(rb) && isempty(stats(mb).lossy)
        @test rb.bound ≈ rd.bound rtol = 1e-6
        for p in (TermSparsity(steps = 1), TermSparsity(mode = :chordal), TermSparsity(mode = :chordal, steps = 1))
            r, ms = aux_time_average(P, merge(params, TP);
                passes = [ts_passes()[1:7]; p; ts_passes()[9:end]])
            rec = only(x for x in compiled(ms).ir.log if x.pass == "TermSparsity")
            # a restriction may be infeasible (bound +∞); otherwise an upper bound is never lower
            @test r.status in ("OPTIMAL", "INFEASIBLE")
            r.status == "OPTIMAL" && @test r.bound >= rd.bound - 1e-5 * abs(rd.bound)
            @test stats(ms).lossy == (rec.data[:lossy] ? ["TermSparsity"] : String[])
            rec.data[:lossy] || @test r.bound ≈ rd.bound rtol = 1e-6
        end
    end
end

@testset "term sparsity: composition (localisers, Homogenise, IdealReduce)" begin
    # Lorenz leading LE through the homogeneous biform on a ball (localiser blocks)
    function le_model(passes)
        m = AuxModel(qmosek())
        x = state!(m, PolyDynamics(3) do y
            [10 * (y[2] - y[1]), y[1] * (28 - y[3]) - y[2], y[1] * y[2] - 8 // 3 * y[3]]
        end)
        z = fibre!(m, Compound(x, 1); domain = ProjectiveSphere())
        set_passes!(m, passes)
        V = auxfunction!(m, :V, Poly(x; deg = 2) ⊗ Homogeneous(z, 2) / q(z))
        @variable(m, B)
        condition!(m, B - growth(z) - Lie(V) >= 0; on = Ball(x, 40; center = [0, 0, 38]) × fibre_domain(z))
        @objective(m, Min, B)
        return m, B
    end
    m0, B0 = le_model(default_passes()); optimize!(m0)
    m1, B1 = le_model(ts_passes()); optimize!(m1)
    @test termination_status(m1) == MOI.OPTIMAL
    @test haskey(compiled(m1).ir.conditions[1].info, :homogeneous)
    @test value(B1) ≈ value(B0) atol = 1e-5
    m2, B2 = le_model(ts_passes(mode = :chordal, steps = 1)); optimize!(m2)
    @test value(B2) >= value(B0) - 1e-5
    # forcing circle: ideal normal forms (products reduced modulo s² + c² − 1)
    for p in (TermSparsity(), TermSparsity(mode = :chordal, steps = 1))
        m = AuxModel(qmosek())
        x = state!(m, Forced(1, 1) do y, s, c
            [-y[1] + s]
        end)
        set_passes!(m, [ts_passes()[1:7]; p; ts_passes()[9:end]])
        V = auxfunction!(m, :V, Poly(x; deg = 1:4))
        @variable(m, γ)
        condition!(m, γ - x[1]^2 - Lie(V) >= 0; on = forcing_circle(x))
        @objective(m, Min, γ)
        optimize!(m)
        c = compiled(m).ir.conditions[1]
        @test haskey(c.info, :ideal)
        md = AuxModel(qmosek())
        xd = state!(md, Forced(1, 1) do y, s, c
            [-y[1] + s]
        end)
        Vd = auxfunction!(md, :V, Poly(xd; deg = 1:4))
        @variable(md, γd)
        condition!(md, γd - xd[1]^2 - Lie(Vd) >= 0; on = forcing_circle(xd))
        @objective(md, Min, γd)
        optimize!(md)
        @test value(γ) >= value(γd) - 1e-6
        p.mode == :block && @test value(γ) ≈ value(γd) atol = 1e-5
    end
end

@testset "term sparsity: forced zeros, Parameter couplings, Gram margin" begin
    slorenz() = PolyDynamics(3) do x
        [10 * (x[2] - x[1]), x[1] * (28 - x[3]) - x[2], x[1] * x[2] - 8 // 3 * x[3]]
    end
    function period_model(passes)
        m = AuxModel(qmosek())
        x = state!(m, slorenz())
        symmetry!(m, [-1, -1, 1])
        forced_zeros!(m, Equilibria())
        set_passes!(m, passes)
        we = [x[3], x[1]^2, x[1] * x[2], x[2]^2, x[3]^2]
        wo = [x[1], x[2], x[1] * x[3], x[2] * x[3]]
        ge = [Lie(w) for w in we]; go = [Lie(w) for w in wo]
        @variable(m, Qe[1:5, 1:5], PSD)
        @variable(m, Qo[1:4, 1:4], PSD)
        @variable(m, B in Parameter(3000.0))
        V = auxfunction!(m, :V, Poly(x; deg = 1:4))
        condition!(m, B * (quad(ge, Qe) + quad(go, Qo)) - quad(Lie.(ge), Qe) - quad(Lie.(go), Qo) + Lie(V) >= 0;
            degree = 6, name = "period")
        @constraint(m, tr(Qe) + tr(Qo) == 1)
        t = gram_margin!(m; cap = 1.0)
        @objective(m, Max, t)
        return m, t
    end
    m0, t0 = period_model(default_passes()); optimize!(m0)
    m1, t1 = period_model(ts_passes()); optimize!(m1)
    @test termination_status(m1) == termination_status(m0)
    @test any(b -> b.F !== nothing, compiled(m1).ir.conditions[1].blocks)    # faces on the term-sparse blocks
    # a feasible margin problem with an explicit forced zero at (1, 0)
    function fz_model(passes)
        m = AuxModel(qmosek())
        x = state!(m, PolyDynamics(2) do y
            [0 * y[1], 0 * y[2]]
        end)
        forced_zeros!(m, [[1, 0]])
        set_passes!(m, passes)
        @variable(m, γ)
        @constraint(m, γ == 0)
        condition!(m, (x[1] - 1)^2 * (1 + x[2]^2) + x[2]^2 * (1 + x[1]^2) + x[2]^4 + γ * (x[1] - 1)^2 >= 0)
        t = gram_margin!(m; cap = 10.0)
        @objective(m, Max, t)
        return m, t
    end
    nosc(pl) = filter(p -> !(p isa Scaling), pl)          # t in original units
    f0, s0 = fz_model(nosc(default_passes())); optimize!(f0)
    for p in (TermSparsity(), TermSparsity(mode = :chordal, steps = 1))
        f1, s1 = fz_model(nosc([ts_passes()[1:7]; p; ts_passes()[9:end]])); optimize!(f1)
        @test termination_status(f1) == MOI.OPTIMAL
        @test any(b -> b.F !== nothing, compiled(f1).ir.conditions[1].blocks)
        @test value(s1) <= value(s0) + 1e-6
        p.mode == :block && @test value(s1) ≈ value(s0) atol = 1e-6
    end
    # Parameter × decision coupling (eliminated in the lowering) with a Gram margin: t = β − 1
    for p in (TermSparsity(), TermSparsity(mode = :chordal))
        m = AuxModel(qmosek())
        x = state!(m, PolyDynamics(1) do y
            [-y[1]]
        end)
        set_passes!(m, [Cancellation(), GramBasis(), SignBlocks(), p])
        @variable(m, q[1:1, 1:1], PSD)
        @variable(m, β in Parameter(3.0))
        condition!(m, β * quad([x[1]], q) - quad([Lie(x[1])], q) >= 0)
        @constraint(m, tr(q) == 1)
        t = gram_margin!(m; cap = 10.0)
        @objective(m, Max, t)
        optimize!(m)
        @test value(t) ≈ 2 atol = 1e-6
    end
    # wrong order: ForcedZeros before TermSparsity is refused
    mw, _ = period_model(AbstractPass[CheckSymmetry(), Cancellation(), GramBasis(), SignBlocks(), Scaling(), ForcedZeros(), TermSparsity()])
    @test_throws ArgumentError compile_ir(mw)
end

@testset "term sparsity: unsupported compositions throw" begin
    m = AuxModel(qmosek())
    x = state!(m, PolyDynamics(3) do y
        [y[2] - y[1], y[3] - y[2], y[1] - y[3]]
    end)
    symmetry!(m, SignedPerm([2, 3, 1], [1, 1, 1]))
    set_passes!(m, ts_passes())
    V = auxfunction!(m, :V, Poly(x; deg = 2))
    @variable(m, B)
    condition!(m, B - sum(x[i]^2 for i in 1:3) - Lie(V) >= 0)
    err = try compile_ir(m); nothing; catch e; e; end
    @test err isa ArgumentError && occursin("TermSparsity", err.msg)
    @test_throws ArgumentError TermSparsity(mode = :clique)
    @test_throws ArgumentError TermSparsity(steps = 0)
end

@testset "term sparsity: overlapping cliques in lowering and check_certificate" begin
    P = lorenz96(; n = 10, degree = 2, observable = :x1sq)
    r, m = aux_time_average(P, merge((n = 10, degree = 2, observable = :x1sq), TP);
        passes = ts_passes(mode = :chordal, steps = 1))
    @test r.status == "OPTIMAL"
    c = compiled(m).ir.conditions[1]
    @test length(c.blocks) > 1
    @test sum(length(b.basis) for b in c.blocks) > length(union((b.basis for b in c.blocks)...))   # cliques overlap
    @test length(check_certificate(m).blocks) == length(c.blocks)
    # an interior (non-optimal) certificate is screened: fix B one unit above the bound
    JuMP.fix(m[:B], r.bound + 1; force = true)
    optimize!(m)
    chk = check_certificate(m)
    @test chk.coverage.checked == chk.coverage.total
    @test chk.screened
    io = IOBuffer(); report(io, m)
    @test occursin("LOSSY", String(take!(io)))
end
