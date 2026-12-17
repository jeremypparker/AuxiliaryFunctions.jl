# lyapunov_sum (P6) via AuxiliaryFunctions: fibres + homogenisation + ideal normal forms.
# Entry point: run_aux(params) -> row.
#
# The problem data store the sphere-projected system already augmented to (x, z).
# Here the base ODE is reconstructed (its first nx components) and the problem is
# written at user level:
#
#   x = state!(m, f);  z = fibre!(m, Compound(x, k); domain = ProjectiveSphere())
#   V = Poly(x) ⊗ Homogeneous(z, degz) / q(z)^(degz/2)
#   B − growth(z) − Lie(V) ≥ 0  on  Ω_x × fibre_domain(z)
#
# The compiler removes the sphere multiplier exactly (Homogenise), replaces the
# forcing-circle multiplier by normal forms (IdealReduce) and uses rectangular
# Gram bases b(x) ⊗ z^{=s}.
#
# params: system (:duffing | :lorenz), k, degx, degz, and optionally
#   ansatz = :rect (default: all x-monomials of degree ≤ degx ⊗ z-forms of degree degz)
#          | :data (exactly the problem file's monomial list, as the naive baseline)
#   tangent = :full (default: Compound of all states, as the problem data)
#           | :mechanical (Duffing only: Compound of the mechanical states (x, v); report 14 §4.
#             The forced cocycle is block triangular with a rotation block, so for bounds
#             B ≥ 0 the mechanical growth bound is a bound on M_k of the 4D system)
#   ball = R² (Duffing only): add the localiser R² − x² − v² ≥ 0. Report 14 §4 proves that
#             x² + v² ≤ 16 is eventually absorbing (W = v²/2 + x⁴/4 − .49x² + .1xv), so every
#             invariant measure lives there and the bound remains valid. Off by default.
@isdefined(AUX_COMMON_LOADED) || include(joinpath(@__DIR__, "common_aux.jl"))
include(joinpath(@__DIR__, "..", "problems", "lyapunov_sum.jl"))

"Sign symmetries: the data's state sign change G lifted to Λᵏ (z_I ↦ Π_{i∈I} G_i z_I), and z ↦ −z."
function le_symmetries(P, base = 1:length(P.fibre.x_idx))
    nx = length(P.fibre.x_idx)
    G = P.symmetries[1].sign[1:nx]
    S = [base[I] for I in _ksubsets(length(base), P.fibre.k)]
    lifted = [prod(G[i] for i in I) for I in S]
    n = nx + length(S)
    return [SignedPerm(collect(1:n), [G; lifted]), SignedPerm(collect(1:n), [ones(Int, nx); fill(-1, length(S))])]
end

function aux_lyapunov(P, params; ansatz = :rect, tangent = :full, passes = nothing)
    t0 = time()
    m = aux_model(params)
    if haskey(params, :tol)          # tighter MOSEK interior-point tolerances (sharp, degenerate optima)
        for a in ("MSK_DPAR_INTPNT_CO_TOL_REL_GAP", "MSK_DPAR_INTPNT_CO_TOL_PFEAS", "MSK_DPAR_INTPNT_CO_TOL_DFEAS")
            set_attribute(m, a, params.tol)
        end
    end
    nx = length(P.fibre.x_idx)
    P.fibre.x_idx == 1:nx || error("expected the state variables first")
    x = state!(m, PolyDynamics([to_known(fi) for fi in P.dynamics.f[1:nx]]))
    base = tangent == :full ? (1:nx) : tangent == :mechanical && P.params.system == :duffing ? (1:2) :
           error("tangent must be :full (or :mechanical for Duffing)")
    z = fibre!(m, Compound(x[base], P.fibre.k); domain = ProjectiveSphere())
    if tangent == :full
        [v.index for v in z] == P.fibre.z_idx || error("fibre variable indices differ from the problem data")
        growth(z) == to_known(P.observable) || error("growth(z) differs from the problem observable Φ")
    end
    foreach(g -> symmetry!(m, g), le_symmetries(P, base))
    passes === nothing || set_passes!(m, passes)
    degz = P.params.degz
    A = if ansatz == :rect
        Poly(x; deg = 0:P.params.degx) ⊗ Homogeneous(z, degz) / q(z)^(degz ÷ 2)
    elseif ansatz == :data
        tangent == :full || error("ansatz = :data needs tangent = :full")
        Span([to_known([mm => 1]) for mm in P.ansatz.V])
    else
        error("ansatz must be :rect or :data")
    end
    V = auxfunction!(m, :V, A)
    @variable(m, B)
    zs = Set(P.fibre.z_idx)          # the data's sphere variables (dropped; fibre_domain(z) adds ours)
    Ω = P.sets.Ω
    eqx = [to_known(h) for h in Ω.eq if !any(mono -> any(in(zs), mono), first.(h))]
    ineqs = [to_known(g) for g in Ω.ineq]
    if haskey(params, :ball)
        P.params.system == :duffing || error("ball is a Duffing option")
        push!(ineqs, params.ball - x[1]^2 - x[2]^2)
    end
    Ωx = BasicSet(ineqs...; eqs = eqx)
    condition!(m, B - growth(z) - Lie(V) >= 0; on = Ωx × fibre_domain(z), name = "lyapunov")
    @objective(m, Min, B)
    return _solve_and_row(P, params, m, B, t0)
end

function run_aux(params::NamedTuple)
    kw = (; (k => v for (k, v) in pairs(problem_kwargs(params)) if !(k in (:ansatz, :tangent, :tol, :ball)))...)
    P = lyapunov_sum(; kw...)
    row, _ = aux_lyapunov(P, params; ansatz = get(params, :ansatz, :rect), tangent = get(params, :tangent, :full))
    return row
end
