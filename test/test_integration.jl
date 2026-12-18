# Interaction tests for the merge of the `scale` (orbit rows, Wedderburn ncomp, row
# scaling, rescale-and-retry), `lyap` (Homogenise, IdealReduce, fibres) and `period`
# (face bases F, Parameter row coefficients, Gram margin, ForcedZeros) branches.
using Test, AuxiliaryFunctions, JuMP, LinearAlgebra, SparseArrays
import MosekTools
const AF = AuxiliaryFunctions

qmosek() = optimizer_with_attributes(MosekTools.Optimizer, "QUIET" => true, "MSK_IPAR_NUM_THREADS" => 2)
cyc(n) = SignedPerm([mod1(i + 1, n) for i in 1:n], ones(Int, n))
static_dyn(n) = PolyDynamics(n) do x
    [0 * x[i] for i in 1:n]
end

@testset "GramBlock: ncomp (Wedderburn) and F (face basis) together" begin
    M = AF.PackedMono{16}
    basis = [AF.mono(M, 1), AF.mono(M, 2), AF.mono(M, 3)]
    b2 = AF.GramBlock{16}(0, basis)
    @test b2.ncomp == 1 && b2.F === nothing && AF.blocksize(b2) == 3
    U = sparse(ComplexF64[1 0 0 0; 0 1 0 0; 0 0 1 1])
    b4 = AF.GramBlock{16}(0, basis, U, false)
    @test b4.ncomp == 1 && b4.F === nothing && AF.blocksize(b4) == 4
    b5 = AF.GramBlock{16}(0, basis, U, false, 2)            # d = 2 components share H (2×2)
    @test b5.ncomp == 2 && b5.F === nothing && AF.blocksize(b5) == 2
    b2.F = sparse(Rational{Int}[1 -1 0])                    # one face vector
    @test AF.blocksize(b2) == 1
end

"max t with γ·(Σx²)² + Σ cyclic x_i²x_{i+1}² − t·Σm² SOS (n = 3), optionally with a cyclic symmetry."
function margin_model(; sym::Bool, passes)
    n = 3
    m = AuxModel(qmosek())
    x = state!(m, static_dyn(n))
    sym && symmetry!(m, cyc(n))
    set_passes!(m, passes)
    p = (sum(x[i]^2 for i in 1:n))^2 + sum(x[i]^2 * x[mod1(i + 1, n)]^2 for i in 1:n) -
        sum(x[i]^3 * x[mod1(i + 1, n)] for i in 1:n) + 1
    @variable(m, γ)
    @constraint(m, γ == 0)
    condition!(m, p + γ >= 0)
    t = gram_margin!(m; cap = 10.0)
    @objective(m, Max, t)
    return m, t
end

@testset "orbit rows × Gram margin: averaged lowering carries t" begin
    passes = [CheckSymmetry(), Cancellation(), GramBasis()]        # monomial blocks, no state scaling
    ms, ts = margin_model(sym = true, passes = passes)
    optimize!(ms)
    @test termination_status(ms) == MOI.OPTIMAL
    c = compiled(ms).ir.conditions[1]
    @test get(c.info, :orbit_rows, false) && all(b -> b.U === nothing, c.blocks)
    m0, t0 = margin_model(sym = false, passes = passes)
    optimize!(m0)
    @test termination_status(m0) == MOI.OPTIMAL
    @test value(ts) ≈ value(t0) atol = 1e-6
    @test 0 < value(t0) < 10
    # with SymmetryBlocks the Gram blocks are symmetry-adapted: a clear error, not a wrong margin
    ma, _ = margin_model(sym = true, passes = [CheckSymmetry(), Cancellation(), GramBasis(), SymmetryBlocks()])
    @test_throws ErrorException compile!(ma)
end

@testset "orbit rows × ForcedZeros: clear error" begin
    m = AuxModel(qmosek())
    x = state!(m, static_dyn(3))
    symmetry!(m, cyc(3))
    forced_zeros!(m, [[0, 0, 0]])
    @variable(m, γ)
    condition!(m, γ * sum(x[i]^2 for i in 1:3) - sum(x[i] * x[mod1(i + 1, 3)] for i in 1:3) >= 0)
    @objective(m, Min, γ)
    err = try
        compile_ir(m); nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("orbit-representative", err.msg)
end

@testset "orbit rows × FreeHomogeneous: basis covers every permuted variable" begin
    m = AuxModel(qmosek())
    x = state!(m, static_dyn(3))
    symmetry!(m, SignedPerm([1, 3, 2], ones(Int, 3)))
    set_passes!(m, [CheckSymmetry(), FreeHomogeneous(), GramBasis(), SymmetryBlocks()])
    @variable(m, a)
    @constraint(m, a == 1)
    condition!(m, a * (x[2]^2 + x[3]^2) >= 0; on = BasicSet(; eqs = [x[1]^2 - 1]))
    optimize!(m)
    c = only(compiled(m).ir.conditions)
    @test AF.is_orbit_rows(c) && c.info[:structured]
    @test Set(Tuple(AF.indices(m)) for b in c.blocks for m in b.basis) == Set([(2,), (3,)])
    @test termination_status(m) == MOI.OPTIMAL
end

"ẋ = −4x, condition β·q·x² − q·Lie(x)² = (β − 16)·q·x² ≥ 0 with Gram X = Y + t on [x]; max t."
function param_model(β0; trq = true, normalize = false)
    m = AuxModel(qmosek())
    x = state!(m, PolyDynamics(1) do x
        [-4x[1]]
    end)
    set_passes!(m, [Cancellation(), GramBasis(), SignBlocks()])
    @variable(m, Q[1:1, 1:1], PSD)
    @variable(m, β in Parameter(β0))
    condition!(m, β * quad([x[1]], Q) - quad([Lie(x[1])], Q) >= 0)
    trq && @constraint(m, tr(Q) == 1)
    t = gram_margin!(m; cap = 10.0, normalize = normalize)
    @objective(m, Max, t)
    return m, β, t, Q
end

@testset "row scaling × Parameter rows: updates are equilibrated too" begin
    m, β, t, _ = param_model(3.0)
    optimize!(m)
    @test value(t) ≈ -13 atol = 1e-6
    # the lowered row was equilibrated (|−13| → 2⁻⁴); the in-place update must use the same factor
    set_parameter_value(β, 20.0)
    optimize!(m)
    @test value(t) ≈ 4 atol = 1e-6
    set_parameter_value(β, 17.0)
    optimize!(m)
    @test value(t) ≈ 1 atol = 1e-6
    # no automatic retry on margin/parameter problems (their drivers search on t and the check)
    @test AF._default_rescale_retries(AF.aux(m)) == 0
end

@testset "relower! (retry path) × parameter rows and post_lower! state" begin
    # x = 2y: (β − 16)·Q·4y², so the margin scales by 4 and the refreshed rows must follow
    m, β, t, _ = param_model(17.0)
    optimize!(m)
    @test value(t) ≈ 1 atol = 1e-6
    # Zeros rows and non-link equalities (column balancing may turn reused user scalars into links)
    nlin() = (num_constraints(m, Vector{AffExpr}, MOI.Zeros),
        num_constraints(m, AffExpr, MOI.EqualTo{Float64}) - length(AF.compiled(m).ir.options[:link_constraints]))
    n1 = nlin()
    AF.relower!(m, [1])
    @test nlin() == n1                   # old rows and links replaced, not duplicated
    optimize!(m)
    @test value(t) ≈ 4 atol = 1e-6
    set_parameter_value(β, 18.0)
    optimize!(m)
    @test value(t) ≈ 8 atol = 1e-6
    # Gram-margin normalisation (post_lower!) is rebuilt on the new Gram variables
    m, β, t, Q = param_model(20.0; trq = false, normalize = true)
    optimize!(m)
    @test value(t) ≈ 1 atol = 1e-6       # tr Y + t = 1, Y ⪰ 0
    n1 = nlin()
    @test length(AF.compiled(m).ir.options[:post_lower_constraints]) == 1
    AF.relower!(m, [1])
    @test nlin() == n1
    @test length(AF.compiled(m).ir.options[:post_lower_constraints]) == 1
    optimize!(m)
    @test termination_status(m) == MOI.OPTIMAL
    @test value(t) ≈ 1 atol = 1e-6
    @test value(Q[1, 1]) ≈ 1 / 16 atol = 1e-6       # (β − 16)·Q·4 = 1
end

@testset "rescale! × ForcedZeros: face bases follow the new units" begin
    # ẋ = x − x³ (equilibria 0, ±1); (x − x³)² ≥ 0 has the face basis x − x³ and Gram X = 1
    m = AuxModel(qmosek())
    x = state!(m, PolyDynamics(1) do x
        [x[1] - x[1]^3]
    end)
    set_passes!(m, [Cancellation(), GramBasis(), SignBlocks(), ForcedZeros()])
    forced_zeros!(m, Equilibria())
    @variable(m, γ)
    @constraint(m, γ == 0)
    condition!(m, (1 + γ) * (x[1] - x[1]^3)^2 >= 0)       # every column vanishes at the equilibria
    t = gram_margin!(m; cap = 10.0)
    @objective(m, Max, t)
    optimize!(m)
    @test termination_status(m) == MOI.OPTIMAL
    @test value(t) ≈ 1 atol = 1e-6                    # X = Y + t = 1
    c = compiled(m).ir.conditions[1]
    @test any(b -> b.F !== nothing && size(b.F, 1) == 1, c.blocks)
    pts = c.info[:forced_zeros]
    u = [1]                                           # x = 2y: (2y − 8y³)², face basis 2y − 8y³
    AF.relower!(m, u)
    for b in c.blocks
        b.F === nothing && continue
        for p in pts
            y = [p[i] * AF.QExt((big(2) // 1)^-u[i]) for i in 1:1]
            vals = [AF.evalmono(mm, y) for mm in b.basis]
            for k in 1:size(b.F, 1)
                @test iszero(sum(AF.QExt(b.F[k, j]) * vals[j] for j in eachindex(vals)))
            end
        end
    end
    optimize!(m)
    @test termination_status(m) == MOI.OPTIMAL
    @test value(t) ≈ 1 atol = 1e-6                    # an untransformed face (y − y³) would be infeasible
    # the retry path reads Gram diagonals of face blocks as Fᵀ X F (no index mismatch)
    @test AF.retry_scales(compiled(m)) isa Vector{Int}
end

"Lorenz leading LE at dx = 2 (homogeneous biform)."
function le_model(passes)
    m = AuxModel(MosekTools.Optimizer)
    set_silent(m)
    x = state!(m, PolyDynamics(3) do x
        [10 * (x[2] - x[1]), x[1] * (28 - x[3]) - x[2], x[1] * x[2] - 8 // 3 * x[3]]
    end)
    z = fibre!(m, Compound(x, 1); domain = ProjectiveSphere())
    passes === nothing || set_passes!(m, passes)
    V = auxfunction!(m, :V, Poly(x; deg = 2) ⊗ Homogeneous(z, 2) / q(z))
    @variable(m, B)
    condition!(m, B - growth(z) - Lie(V) >= 0; on = Ball(x, 40; center = [0, 0, 38]) × fibre_domain(z))
    @objective(m, Min, B)
    return m, B
end

@testset "Cancellation (kernel_of_rows) × Homogenise row transforms" begin
    λ0 = (-11 + sqrt(1201)) / 2
    m, B = le_model(nothing)
    optimize!(m)
    @test termination_status(m) == MOI.OPTIMAL
    ir = compiled(m).ir
    rec = only(r for r in ir.log if r.pass == "Cancellation")
    @test rec.data[:after] <= rec.data[:before]                # ran on the transformed rows
    @test haskey(ir.conditions[1].info, :row_transforms)
    m2, B2 = le_model([CheckSymmetry(), Homogenise(), IdealReduce(), GramBasis(), SignBlocks(), Scaling()])
    optimize!(m2)
    @test termination_status(m2) == MOI.OPTIMAL
    @test value(B) ≈ value(B2) atol = 1e-5
    @test λ0 - 1e-5 <= value(B) <= λ0 + 1e-4
end
