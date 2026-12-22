# Unit tests: orbit-representative IR build (rows and columns generated directly in
# invariant coordinates), orbit-aware cancellation, non-abelian symmetry blocks.
using Test, AuxiliaryFunctions, JuMP
import MosekTools
const AF = AuxiliaryFunctions

quiet() = optimizer_with_attributes(MosekTools.Mosek.Optimizer, "QUIET" => true)
shift(n) = SignedPerm([mod1(i + 1, n) for i in 1:n], ones(Int, n))
reflect(n) = SignedPerm([mod1(2 - i, n) for i in 1:n], ones(Int, n))
const NOSYM = [CheckSymmetry(), Cancellation(), GramBasis(), SignBlocks(), Scaling()]

l96(n; F = 8) = QuadraticDynamics(fill(F, n), [(i, i, -1) for i in 1:n],
    vcat([(i, mod1(i + 1, n), mod1(i - 1, n), 1) for i in 1:n], [(i, mod1(i - 2, n), mod1(i - 1, n), -1) for i in 1:n]))

"Upper bound on ⟨x₁²+…⟩/n style observable with V of degree `deg`; returns (bound, model)."
function l96_bound(n, deg; sym = true, passes = nothing, obs = x -> sum(x[i]^2 for i in 1:n) / (2n))
    m = AuxModel(quiet(); top_kernel = false)
    x = state!(m, l96(n))
    sym && symmetry!(m, shift(n))
    passes === nothing || set_passes!(m, passes)
    V = auxfunction!(m, :V, Poly(x; deg = 1:deg))
    @variable(m, B)
    condition!(m, B - obs(x) - Lie(V) >= 0)
    @objective(m, Min, B)
    optimize!(m)
    @test termination_status(m) == MOI.OPTIMAL
    return value(B), m
end

@testset "SymGroup canonicalisation" begin
    M = AF.PackedMono{16}
    G = AF.SymGroup([shift(5)])
    @test AF.npermutations(G) == 5
    rep, s, o = AF.canon(G, AF.mono(M, 3, 4))
    @test rep == AF.mono(M, 1, 2) && s == 1 && o == 5
    # signed 4-cycle with g⁴ = −1: odd monomials are inconsistent
    g = SignedPerm([2, 3, 4, 1], [1, 1, 1, -1])
    G2 = AF.SymGroup([g])
    @test AF.order(G2) == 8
    @test AF.canon(G2, AF.mono(M, 2))[2] == 0
    @test AF.canon(G2, AF.mono(M, 1, 1))[2] != 0
    @test AF.canon(G2, AF.mono(M, 1, 3))[2] == 0          # g² maps x₁x₃ to −x₁x₃
    # diagonal generators go to the kernel K
    G3 = AF.SymGroup([SignSymmetry([-1, -1, 1]), shift(3)])
    @test AF.npermutations(G3) == 3
end

@testset "orbit-representative build (Lorenz-96, cyclic)" begin
    for (n, deg) in ((6, 2), (5, 4))
        bs, ms = l96_bound(n, deg)
        b0, m0 = l96_bound(n, deg; sym = false)
        @test bs ≈ b0 rtol = 1e-6
        ir = compiled(ms).ir
        c = ir.conditions[1]
        @test get(c.info, :orbit_rows, false) == true
        # every row is the representative of its orbit
        G = c.info[:orbit_group]
        @test all(AF.canon(G, mm)[1] == mm for mm in c.monos)
        @test size(c.C, 1) < size(compiled(m0).ir.conditions[1].C, 1) ÷ (n - 1)
    end
    # x₁² is not shift-invariant: the build must reject the declared symmetry
    @test_throws ArgumentError l96_bound(6, 2; obs = x -> x[1]^2)
end

@testset "non-abelian symmetry blocks (dihedral)" begin
    static_dyn(n) = PolyDynamics(n) do x
        [0 * x[i] for i in 1:n]
    end
    function solve_min(n, p; gens, passes = nothing)
        m = AuxModel(quiet())
        x = state!(m, static_dyn(n))
        foreach(g -> symmetry!(m, g), gens)
        passes === nothing || set_passes!(m, passes)
        @variable(m, γ)
        condition!(m, γ - p(x) >= 0)
        @objective(m, Min, γ)
        optimize!(m)
        @test termination_status(m) == MOI.OPTIMAL
        return value(γ), stats(m), compiled(m).ir
    end
    n = 5
    p5(x) = -sum(x[i]^4 for i in 1:n) + sum(x[i] * x[mod1(i + 1, n)] for i in 1:n) +
            sum(x[i]^2 * x[mod1(i + 2, n)] for i in 1:n) + sum(x[i]^2 * x[mod1(i - 2, n)] for i in 1:n)
    γd, sd, ird = solve_min(n, p5; gens = [shift(n), reflect(n)])
    γc, sc, _ = solve_min(n, p5; gens = [shift(n)])
    γ0, s0, _ = solve_min(n, p5; gens = SignedPerm[], passes = NOSYM)
    @test γd ≈ γ0 rtol = 1e-6
    @test γc ≈ γ0 rtol = 1e-6
    log = join((r.summary for r in ird.log), " | ")
    @test !occursin("not abelian", log)
    @test sd.max_block <= sc.max_block
    @test sd.n_rows < sc.n_rows
end
