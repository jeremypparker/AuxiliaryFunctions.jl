# lyapunov_hamiltonian (P8) via AuxiliaryFunctions. Entry point: run_aux(params) -> row.
#
# Generic 3-dof Hamiltonian on {H = E}; upper bounds on the sum of the top k LEs.
# Written at user level from the base field (P.fibre.f), not the augmented polynomials:
#
#   x = state!(m, f);  z = fibre!(m, Compound(x, k); domain = ProjectiveSphere())
#   V = Poly(x; deg ≤ degx) ⊗ Homogeneous(z, degz) / q(z)^(degz/2)
#   B − growth(z) − Lie(V) ≥ 0  on  {H = E} × fibre_domain(z)
#
# Compiler: Homogenise removes the sphere multiplier exactly; IdealReduce works modulo
# H − E (normal forms; no energy multiplier); the
# ball 2E + c − |x|² is dropped by default (it lies in the quadratic module of the
# energy ideal, report 25 §1, so dropping it loses nothing).
#
# params: k, degx, degz (E = 3), and optionally
#   ball = true      keep the ball localiser (as the naive baseline)
#   pweight = 1|2    IdealReduce weight on p (default 1: lead q3⁴; 2 makes p3² lead but NF raises
#                    the total degree and the Gram bases grow ~3×, measured at k = 1 (2,2))
#   scale = :none | :auto   Scaling pass state scales (default :none: on {H = 3}, |x| = O(1))
@isdefined(AUX_COMMON_LOADED) || include(joinpath(@__DIR__, "common_aux.jl"))
include(joinpath(@__DIR__, "..", "problems", "lyapunov_hamiltonian.jl"))

function aux_lyapunov_hamiltonian(P, params; passes = nothing)
    t0 = time()
    m = aux_model(params)
    nx = 6
    k = P.params.k
    x = state!(m, PolyDynamics([to_known(fi) for fi in P.fibre.f]))
    z = fibre!(m, Compound(x, k); domain = ProjectiveSphere())
    [v.index for v in z] == P.fibre.z_idx || error("fibre variable indices differ from the problem data")
    growth(z) == to_known(P.observable) || error("growth(z) differs from the problem observable Φ")
    n = nx + length(z)
    symmetry!(m, SignedPerm(collect(1:n), [ones(Int, nx); fill(-1, length(z))]))    # z → −z
    if passes === nothing
        w = get(params, :pweight, 1)
        sc = get(params, :scale, :none) == :auto ? Scaling() : Scaling(scales = zeros(Int, n))
        passes = AbstractPass[CheckSymmetry(), Homogenise(), IdealReduce(weights = Dict(i => w for i in 4:6)),
                              Cancellation(), GramBasis(), SymmetryBlocks(), SignBlocks(), sc]
    end
    set_passes!(m, passes)
    degz = P.params.degz
    V = auxfunction!(m, :V, Poly(x; deg = 0:P.params.degx) ⊗ Homogeneous(z, degz) / q(z)^(degz ÷ 2))
    @variable(m, B)
    energy = to_known(P.sets.Ω.eq[1])                 # H − E
    ineqs = get(params, :ball, false) ? [to_known(P.sets.Ω.ineq[1])] : AF.KnownPoly[]
    condition!(m, B - growth(z) - Lie(V) >= 0; on = BasicSet(ineqs...; eqs = [energy]) × fibre_domain(z),
               name = "lyapunov")
    @objective(m, Min, B)
    return _solve_and_row(P, params, m, B, t0)
end

function run_aux(params::NamedTuple)
    kw = (; (k => v for (k, v) in pairs(problem_kwargs(params)) if !(k in (:ball, :pweight, :scale)))...)
    P = lyapunov_hamiltonian(; kw...)
    row, _ = aux_lyapunov_hamiltonian(P, params)
    return row
end
