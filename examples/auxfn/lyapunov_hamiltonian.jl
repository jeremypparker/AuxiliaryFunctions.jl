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
using Printf
const HAVE_SCS = try                     # optional first-order solver (solver = :scs)
    @eval Main using SCS
    true
catch
    false
end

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

# ---------------------------------------------------------------------------------------------
# Shifted-spectrum formulation (formulation = :shifted; src/shifted.jl, report 26):
#
#   w = fibre!(m, Compound(x, k))                 linear fibre, or with sub = :primitive
#   w = fibre!(m, Subbundle(Compound(x, k), primitive_subbundle(Ω, k)))   Ω = conserved 2-form
#   U(x, w) = wᵀU(x)w, U ∈ Poly(x; deg ≤ degx) ⊗ Homogeneous(w, 2)
#   U − |w|² ≥ 0,  C|w|² − U ≥ 0,  2βU − Lie(U) − s|w|² ≥ 0 on {H = E}; bisection on β, max s
#
# Rows are x-monomials × w-quadratic forms (21 at k = 1, 105 at k = 2, 3 with sub = :primitive)
# instead of the projective formulation's w-quartic ones. degz is ignored (the metric is
# quadratic in w; pass degz = 0 to keep the problem constructor cheap). Extra params: sub = :full | :primitive (default :primitive for k ≥ 2),
# ball = true (add the redundant ball 2E + c − |x|² ≥ 0 as a quadratic localiser: then the
# default certificate degree is degx + 2, which the quartic H − E alone cannot use), xdeg
# (certificate x-degree, default max(degx + 2, 4) so that the quartic H − E acts), proj = true
# (degx = 0 only: impose the q-only shifted condition on {V(q) ≤ E}), mball = true (metric and
# cap conditions on the ball at degree degx), solver = :mosek | :scs (eps, default 1e-6; the
# feasibility verdict then needs margin > 100·eps), cap,
# lo, hi, rtol.
const SHIFTED_KEYS = (:formulation, :sub, :xdeg, :cap, :proj, :mball, :solver, :eps, :lo, :hi, :rtol, :ball, :pweight, :scale)

"`setup(m)` for `shifted_spectrum_bound`/`shifted_feasibility` on P8 (see the header); returns (setup, info)."
function ham_shifted_setup(P, params)
    k = P.params.k
    degx = P.params.degx
    sub = get(params, :sub, k >= 2 ? :primitive : :full)
    useball = get(params, :ball, false)
    xdeg = get(params, :xdeg, useball ? degx + 2 : max(degx + 2, 4))
    iseven(xdeg) || (xdeg += 1)
    energy = to_known(P.sets.Ω.eq[1])                 # H − E
    domain = useball ? BasicSet(to_known(P.sets.Ω.ineq[1]); eqs = [energy]) : BasicSet(; eqs = [energy])
    # constant metric: the shifted condition 2βU − AᵀU − UA only involves q (A = Df^[k], Df depends on
    # q through Hess V), so impose it on the exact projection {V(q) ≤ E} of the energy surface (proj = true)
    # mball = true: impose U − |w|² ≥ 0 and C|w|² − U ≥ 0 on the ball {|x|² ≤ 2E + c} ⊇ {H = E} at the
    # metric's own degree (sufficient; rows x-deg ≤ degx instead of ≤ xdeg)
    mball = get(params, :mball, false)
    ballset = BasicSet(to_known(P.sets.Ω.ineq[1]))
    proj = get(params, :proj, false)
    proj && degx != 0 && error("proj = true needs a constant metric (degx = 0)")
    if proj
        domain = BasicSet(P.hamiltonian.E - to_known(P.hamiltonian.V))
        xdeg = get(params, :xdeg, 4)
    end
    info = Dict{Symbol,Any}(:sub => sub, :xdeg => xdeg, :useball => useball, :proj => proj, :mball => mball)
    setup = m -> begin
        x = state!(m, PolyDynamics([to_known(fi) for fi in P.fibre.f]))
        if sub == :primitive
            Ωs = conserved_two_forms(m, x)
            length(Ωs) == 1 || error("expected one conserved 2-form, found $(length(Ωs))")
            w = fibre!(m, Subbundle(Compound(x, k), primitive_subbundle(Ωs[1], k)); name = :w)
        else
            w = fibre!(m, Compound(x, k); name = :w)
        end
        info[:m] = length(w)
        n = 6 + length(w)
        set_passes!(m, AbstractPass[CheckSymmetry(), Homogenise(), IdealReduce(), Cancellation(), GramBasis(),
                                    SymmetryBlocks(), SignBlocks(), Scaling(scales = zeros(Int, n))])
        (w = w, U = Poly(x; deg = 0:degx) ⊗ Homogeneous(w, 2), on = domain, xdegree = xdeg,
         metric_xdegree = degx == 0 ? 0 : mball ? degx : xdeg, metric_on = degx == 0 ? FreeSet() : mball ? ballset : domain)
    end
    return setup, info
end

function aux_lyapunov_hamiltonian_shifted(P, params)
    t0 = time()
    k = P.params.k
    setup, info = ham_shifted_setup(P, params)
    sub, xdeg, useball, proj, mball = info[:sub], info[:xdeg], info[:useball], info[:proj], info[:mball]
    threads = get(params, :threads, 8)
    tl = Float64(get(params, :time_limit, 600.0))
    solver = get(params, :solver, :mosek)
    if solver == :scs
        # first-order (ADMM, sparse LDL of the KKT): memory ~ nnz, no dense Schur complement
        HAVE_SCS || error("solver = :scs needs SCS in the active environment")
        optimizer = () -> Base.invokelatest(Main.SCS.Optimizer)
        eps = get(params, :eps, 1e-6)
        configure = m -> begin
            set_attribute(m, "eps_abs", eps); set_attribute(m, "eps_rel", eps)
            set_attribute(m, "max_iters", 200_000)
            set_time_limit_sec(m, tl)
        end
        mtol = 100eps
    else
        optimizer = MosekTools.Optimizer
        configure = m -> begin
            set_attribute(m, "MSK_IPAR_NUM_THREADS", threads)
            set_time_limit_sec(m, tl)
        end
        mtol = 1e-7
    end
    r = shifted_spectrum_bound(setup; optimizer, lo = get(params, :lo, 0.0),
                               hi = get(params, :hi, 4.0 * k), cap = get(params, :cap, 100),
                               rtol = get(params, :rtol, 1e-3), atol = 1e-4, configure, margin_tol = mtol)
    total = time() - t0
    hist = join([@sprintf("%.5g:%s%s", h.beta, h.status == MOI.OPTIMAL ? "" : string(h.status) * ":",
                          isnan(h.margin) ? "NaN" : @sprintf("%.2e", h.margin)) for h in r.history], " ")
    m = r.model
    if m === nothing
        return (problem = P.name, method = "aux", params = aux_paramstring(params), n = P.n, degree = P.degree,
                bound = NaN, status = "INFEASIBLE_ALL", build_s = 0.0, solve_s = total, total_s = total,
                peak_gb = Sys.maxrss() / 2^30, n_psd_blocks = -1, max_block = -1, n_rows = -1,
                notes = "shifted: no feasible β in [lo, hi]; bisection " * hist)
    end
    chk = certificate_check(m)
    chkstr = join([@sprintf("%s res %.1e eig %.1e", c.name, c.max_residual, c.min_eig) for c in chk], ", ")
    st = stats(m)
    notes = "solver=$(solver); " * @sprintf("shifted k=%d sub=%s m=%d xdeg=%d ball=%s proj=%s mball=%s cap=%s: β=%.6g margin=%.3e → bound β−s/2C; ", k, sub,
                     info[:m], xdeg, string(useball), string(proj), string(mball), string(get(params, :cap, 100)), r.beta, r.margin) *
            "bisection ($(length(r.history)) SDPs, bracket [$(round(r.lo, sigdigits = 6)), $(round(r.hi, sigdigits = 6))]): " *
            hist * "; check: " * chkstr
    row = aux_row(P, params, m, r.bound, st.build_s + st.lower_s, total - st.build_s - st.lower_s; notes)
    return merge(row, (status = string(termination_status(m)),))
end

function run_aux(params::NamedTuple)
    kw = (; (k => v for (k, v) in pairs(problem_kwargs(params)) if !(k in SHIFTED_KEYS))...)
    P = lyapunov_hamiltonian(; kw...)
    if get(params, :formulation, :projective) == :shifted
        return aux_lyapunov_hamiltonian_shifted(P, params)
    end
    row, _ = aux_lyapunov_hamiltonian(P, params)
    return row
end
