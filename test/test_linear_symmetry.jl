using Test, AuxiliaryFunctions, JuMP, Clarabel, LinearAlgebra
const AF = AuxiliaryFunctions

const R2 = [-1//2 -1//2; 3//2 -1//2]
const HH_ROT = LinearAction(kron(Matrix{Int}(I, 2, 2), R2))
const HH_REF = SignSymmetry([-1, 1, -1, 1])

hh_dynamics() = PolyDynamics(4) do z
    a, b, u, v = z
    [u, v, -a - 2a*b, -b - 3a^2 + b^2]
end

function hh_model(symmetry, degree; ideal = true, parametric = false)
    m = AuxModel(Clarabel.Optimizer)
    set_silent(m)
    z = state!(m, hh_dynamics())
    a, b, u, v = z
    r2 = 3a^2 + b^2
    H = (3u^2 + v^2 + r2)/2 + 3a^2*b - b^3/3
    symmetry in (:reflection, :dihedral) && symmetry!(m, HH_REF)
    symmetry in (:cyclic, :dihedral) && symmetry!(m, HH_ROT)
    ideal || set_passes!(m, filter(p -> !(p isa IdealReduce), default_passes()))
    V = auxfunction!(m, :V, Poly(z; deg = 1:(degree-1)))
    @variable(m, B)
    condition!(m, B - r2 - Lie(V) >= 0; on = BasicSet(1 - r2; eqs = [H - 1//8]), degree,
        name = "average", parametric = parametric ? -r2 : nothing)
    @objective(m, Min, B)
    return m, B, H
end

@testset "Linear action, exact closure and Henon-Heiles invariance" begin
    C = AF.LinearGroup([LinearAction([0 -1; 1 -1])]; nvars = 3)
    @test AF.order(C) == 3
    @test all(A -> A[3, :] == [0, 0, 1], C.matrices)
    G = AF.LinearGroup([HH_ROT, HH_REF]; nvars = 4)
    @test AF.order(G) == 6
    @test length(unique(G.conjugacy)) == 3
    @test all(A * B in G.matrices for A in G.matrices, B in G.matrices)
    @test HH_ROT.matrix^3 == I
    @test_throws ArgumentError LinearAction([1 0; 0 0])
    @test_throws ArgumentError LinearAction(Float64.(R2))
    @test_throws ArgumentError AF.LinearGroup([LinearAction([1 1; 0 1])]; nvars = 2, maxorder = 12)
    _, _, H = hh_model(:dihedral, 4)
    @test all(A -> AF.is_invariant(LinearAction(A), H.p), G.matrices)
    T, M = Rational{Int}, AF.PackedMono{16}
    dyn = AF.to_kernel(hh_dynamics(), T, M)
    @test AF.equivariant(dyn, G, T, M)

    m = AuxModel()
    x = state!(m, hh_dynamics())
    symmetry!(m, HH_ROT)
    @variable(m, B)
    condition!(m, B - x[2]^2 >= 0)
    @test_throws ArgumentError compile_ir(m)

    m = AuxModel()
    x = state!(m, PolyDynamics(2) do x
        [x[1], 2x[2]]
    end)
    symmetry!(m, LinearAction(R2))
    @variable(m, L)
    condition!(m, L - (1 + 0 * x[1]) >= 0)
    @test_throws ArgumentError compile_ir(m)
end

@testset "Henon-Heiles time average and block sizes" begin
    for ideal in (true, false)
        solutions = map((:none, :reflection, :dihedral)) do symmetry
            m, B, _ = hh_model(symmetry, 4; ideal)
            optimize!(m)
            @test is_solved_and_feasible(m)
            c = only(compiled(m).ir.conditions)
            @test haskey(c.info, :ideal) == ideal
            @test haskey(c.info, :linear_rows) == (symmetry == :dihedral)
            if symmetry == :dihedral
                result = check_certificate(m)
                @test !result.screened && result.coverage.checked == 0
                @test occursin("linear symmetry", only(result.coverage.skipped))
                @test any(b -> b.ncomp == 2, c.blocks)
                passes = default_passes()
                insert!(passes, findfirst(p -> p isa SignBlocks, passes), TermSparsity())
                @test_throws ArgumentError compile_ir(m; passes)
            end
            value(B), stats(m)
        end
        (b0, s0), (br, sr), (bd, sd) = solutions
        @test bd ≈ b0 atol = 2e-6
        @test br ≈ b0 atol = 2e-6
        @test 0 < bd < 1
        @test sd.max_block < sr.max_block < s0.max_block
        @test sd.n_rows < sr.n_rows <= s0.n_rows
    end
end

@testset "Linear Gram closure, complex blocks and sphere fibres" begin
    G = AF.LinearGroup([LinearAction(R2)]; nvars = 2)
    M = AF.PackedMono{16}
    projection = AF.LinearReynolds(G, AF.SPoly{Rational{Int},16})
    b = AF._linear_basis([AF.mono(M, 1)], projection, G)
    @test b == [AF.mono(M, 1), AF.mono(M, 2)]
    ib = only(AF.isotypic_blocks(G, projection, b))
    @test ib.hermitian && ib.m == ib.d == 1

    # A rational conjugate of the quaternion group action on the quaternions.
    li = SignedPerm([2, 1, 4, 3], [-1, 1, -1, 1])
    lj = SignedPerm([3, 4, 1, 2], [-1, 1, 1, -1])
    S = Diagonal([1, 2, 3, 4])
    qi = LinearAction(S * AF._action_matrix(li, 4) / S)
    qj = LinearAction(S * AF._action_matrix(lj, 4) / S)
    Q = AF.LinearGroup([qi, qj]; nvars = 4)
    @test AF.order(Q) == 8
    rq = AF.LinearReynolds(Q, AF.SPoly{Rational{Int},16})
    bq = [AF.mono(M, i) for i in 1:4]
    qb = only(AF.isotypic_blocks(Q, rq, bq))
    @test qb.hermitian && qb.m == qb.d == 2
    for P in AF._linear_action_matrices(Q, rq, bq)
        rho = (qb.U \ (P * qb.U))[1:2:end, 1:2:end]
        @test P * qb.U ≈ qb.U * kron(rho, Matrix{Int}(I, 2, 2))
    end

    m = AuxModel(Clarabel.Optimizer)
    set_silent(m)
    x = state!(m, PolyDynamics(2) do x
        [-x[1], -x[2]]
    end)
    z = fibre!(m, Compound(x, 1); domain = ProjectiveSphere())
    Rz = [3//5 4//5; 4//5 -3//5]
    Z = zeros(Int, 2, 2)
    symmetry!(m, LinearAction([R2 Z; Z Rz]))
    @variable(m, B)
    condition!(m, B - (2z[1] + z[2])^2 >= 0; on = FreeSet() × fibre_domain(z))
    @objective(m, Min, B)
    optimize!(m)
    @test is_solved_and_feasible(m)
    @test value(B) ≈ 5 atol = 1e-7
    @test haskey(only(compiled(m).ir.conditions).info, :homogeneous)
end


# Deliberately expand each linear form independently and rank a dense matrix.
# This reference uses neither the factored action nor sparse polynomial pivots.
function dense_reynolds(G, monos::Vector{M}) where {B,M<:AF.PackedMono{B}}
    P = AF.SPoly{AF.QQ,B}
    w = AF.MonoWork()
    vars = [[P(Dict(AF.mono(M, j) => A[i,j] for j in axes(A, 2) if !iszero(A[i,j])))
             for i in axes(A, 1)] for A in G.matrices]
    result = P[]
    for m in monos
        out = P()
        for v in vars
            image = P(one(AF.QQ))
            for j in AF.indices(m)
                linear = get(() -> P(AF.mono(M, j), one(AF.QQ)), v, j)
                image = AF.mul!(P(), image, linear, one(AF.QQ), w)
            end
            AF.add!(out, image, inv(AF.QQ(AF.order(G))))
        end
        push!(result, out)
    end
    return result
end

function dense_row_map(c::AF.ConditionIR{T,B}, G, input) where {T,B}
    P = AF.SPoly{AF.QQ,B}
    cols = dense_reynolds(G, input)
    if haskey(c.info, :ideal)
        nf = AF.NFReducer([AF.convert_poly(P, c.equalities[k]) for k in c.info[:ideal]], c.info[:ideal_leads])
        cols = [AF.normal_form(nf, p) for p in cols]
    end
    support = sort!(unique!([m for p in cols for (m, _) in p]))
    A = [p[m] for m in support, p in cols]
    pivot_col = zeros(Int, length(support))
    for j in axes(A, 2)
        for i in axes(A, 1)
            iszero(A[i, j]) && continue
            k = pivot_col[i]
            if k == 0
                pivot_col[i] = j
                break
            end
            A[i:end, j] .-= (A[i, j] / A[i, k]) .* A[i:end, k]
        end
    end
    pivots = Set(support[pivot_col .!= 0])
    return Dict(m => [(mm, cc) for (mm, cc) in p if mm in pivots] for (m, p) in zip(input, cols)), pivots
end

@testset "Sparse linear projections and dense reference" begin
    # Conjugate and interleave the two pairs, removing the diagonal reflection.
    S = AF.QQ[1 1; 1 2]
    change = kron(Matrix{Int}(I, 2, 2), S)
    perm = [1, 3, 2, 4]
    mats = [change * AF._action_matrix(g, 4) / change for g in (HH_ROT, HH_REF)]
    Gc = AF.LinearGroup([LinearAction(A[perm, perm]) for A in mats]; nvars = 4)
    Rc = AF.LinearReynolds(Gc, AF.SPoly{Rational{Int},16})
    basis = AF.monomials_of(AF.PackedMono{16}, 1:4, 0:3)
    @test !isdiag(Gc.matrices[last(Gc.dihedral3)])
    @test [AF.reynolds(Rc, m) for m in basis] == dense_reynolds(Gc, basis)
    @test sum(b -> b.m*b.d, AF.isotypic_blocks(Gc, Rc, basis)) == length(basis)

    for ideal in (true, false)
        m, B, _ = hh_model(:dihedral, 4; ideal)
        optimize!(m)
        cp = compiled(m)
        c = only(cp.ir.conditions)
        G = cp.ir.options[:linear_group]
        R = cp.ir.options[:linear_projection]
        M = eltype(c.monos)
        monos = AF.monomials_of(M, 1:4, 0:4)
        @test [AF.reynolds(R, m) for m in monos] == dense_reynolds(G, monos)
        rows, pivots = c.info[:linear_row_cache]
        dense, dpivots = dense_row_map(c, G, sort!(collect(keys(rows))))
        @test dpivots == pivots
        @test all(Dict(rows[m]) == Dict(dense[m]) for m in keys(rows))

        ref, rb, _ = hh_model(:dihedral, 4; ideal)
        ir = compile_ir(ref)
        rc = only(ir.conditions)
        refblocks = empty(rc.blocks)
        for (localiser, basis) in unique([(b.localiser, b.basis) for b in rc.blocks])
            for ib in AF._numerical_linear_blocks(G, R, basis)
                push!(refblocks, eltype(refblocks)(localiser, basis,
                    AF.sparse(ib.U), ib.hermitian, ib.d))
            end
        end
        rc.blocks = refblocks
        rc.info[:linear_row_cache] = (dense, dpivots)
        _, _, lowered, _ = AF.lower!(ref, ir)
        optimize!(ref; ignore_optimize_hook = true)
        @test is_solved_and_feasible(ref)
        @test value(rb) ≈ value(B) atol = 2e-6
        @test only(lowered).nrows == stats(m).n_rows
        @test sort(only(lowered).blocks) == sort(only(cp.conditions).blocks)
    end
end

@testset "D3 Gram copies modulo the energy ideal" begin
    m, _, _ = hh_model(:dihedral, 8)
    c = only(compile_ir(m).conditions)
    for localiser in unique([b.localiser for b in c.blocks])
        blocks = filter(b -> b.localiser == localiser, c.blocks)
        basis = first(blocks).basis
        nf = AF.ideal_reducer(c)
        polys = [AF.normal_form(nf, m) for m in basis]
        pivots = Dict{eltype(basis),eltype(polys)}()
        foreach(p -> AF.polynomial_pivot!(pivots, p), polys)
        @test sum(b -> size(b.U, 2), blocks) == length(pivots) < length(basis)
    end
end

@testset "Linear row cache survives parameter updates and re-lowering" begin
    m, B, _ = hh_model(:dihedral, 4; parametric = true)
    optimize!(m)
    v = value(B)
    ir = compiled(m).ir
    c = only(ir.conditions)
    rows = c.info[:linear_row_cache]
    grams = c.info[:linear_gram_columns]
    set_condition_parameter!(m, "average", 1//2)
    optimize!(m)
    @test value(B) ≈ 1.5v atol = 2e-6
    @test c.info[:linear_row_cache] === rows

    AF.relower!(m, zeros(Int, 4))
    @test c.info[:linear_gram_columns] === grams
    @test c.info[:linear_row_cache] === rows

    AF.relower!(m, [1, 1, -1, -1])
    scaled, pivots = c.info[:linear_row_cache]
    fresh, fpivots = AF.linear_row_map(c, ir.options[:linear_group])
    @test pivots == fpivots == last(rows)
    @test all(Dict(scaled[m]) == Dict(fresh[m]) for m in keys(fresh))
    optimize!(m)
    @test is_solved_and_feasible(m)
    @test value(B) ≈ 1.5v atol = 2e-6
end
