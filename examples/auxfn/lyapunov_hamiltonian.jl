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
    set_passes!(m, with_term_sparsity(passes, params))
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
# Restrict square roots to at most linear momentum in the shifted condition.
# This is a sufficient certificate using a subspace of the standard SOS basis.
struct HamLinearMomentumGrams <: AbstractPass end

function AF.run_pass!(::HamLinearMomentumGrams, ir::ProblemIR)
    for c in ir.conditions
        c.name == "shifted" || continue
        for block in c.blocks
            filter!(m -> count(i -> 4 <= i <= 6, AF.indices(m)) <= 1, block.basis)
        end
    end
end

const SHIFTED_KEYS = (:formulation, :sub, :xdeg, :cap, :proj, :mball, :solver, :eps, :lo, :hi, :rtol, :ball, :pweight, :scale, :metric_support, :beta, :rounds, :vdeg, :warm_beta, :max_iters, :seed_beta, :trace_target, :degq, :mproj, :nowarm, :cache)

"`setup(m)` for `shifted_spectrum_bound`/`shifted_feasibility` on P8 (see the header); returns (setup, info)."
function ham_shifted_setup(P, params)
    k = P.params.k
    degx = P.params.degx
    degq = get(params, :degq, 0)
    mdeg = max(degx, degq)
    sub = get(params, :sub, k >= 2 ? :primitive : :full)
    useball = get(params, :ball, false)
    xdeg = get(params, :xdeg, useball ? mdeg + 2 : max(mdeg + 2, 4))
    iseven(xdeg) || (xdeg += 1)
    energy = to_known(P.sets.Ω.eq[1])                 # H − E
    domain = useball ? BasicSet(to_known(P.sets.Ω.ineq[1]); eqs = [energy]) : BasicSet(; eqs = [energy])
    # constant metric: the shifted condition 2βU − AᵀU − UA only involves q (A = Df^[k], Df depends on
    # q through Hess V), so impose it on the exact projection {V(q) ≤ E} of the energy surface (proj = true)
    # mball = true: impose U − |w|² ≥ 0 and C|w|² − U ≥ 0 on the ball {|x|² ≤ 2E + c} ⊇ {H = E} at the
    # metric's own degree (sufficient; rows x-deg ≤ degx instead of ≤ xdeg)
    mball = get(params, :mball, false)
    ballset = BasicSet(to_known(P.sets.Ω.ineq[1]))
    mproj = get(params, :mproj, false)
    mproj && !(degx == 0 && degq > 0) && error("mproj = true needs a position-only metric (degx = 0, degq ≥ 1)")
    proj = get(params, :proj, false)
    proj && mdeg != 0 && error("proj = true needs a constant metric (degx = degq = 0)")
    qset = BasicSet(P.hamiltonian.E - to_known(P.hamiltonian.V))
    if proj
        domain = qset
        xdeg = get(params, :xdeg, 4)
    end
    info = Dict{Symbol,Any}(:sub => sub, :xdeg => xdeg, :useball => useball, :proj => proj,
                            :mball => mball, :mproj => mproj, :degq => degq)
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
        ps = AbstractPass[CheckSymmetry(), Homogenise(), IdealReduce(), Cancellation(), GramBasis()]
        support = get(params, :metric_support, :full)
        if support == :q
            state_ansatz = Poly(x[1:3]; deg = 0:degx)
        elseif support in (:mixed_q, :mixed_qp)
            state_ansatz = Poly(x; deg = 0:2) ⊕ Poly(x[1:3]; deg = 3:degx)
            if support == :mixed_qp
                state_ansatz = state_ansatz ⊕ (Poly(x[1:3]; deg = 2:(degx - 1)) ⊗ Poly(x[4:6]; deg = 1:1))
            end
            push!(ps, HamLinearMomentumGrams())
        else
            state_ansatz = Poly(x; deg = 0:degx)
        end
        append!(ps, [SymmetryBlocks(), SignBlocks(), Scaling(scales = zeros(Int, n))])
        set_passes!(m, with_term_sparsity(ps, params))
        degq > degx && (state_ansatz = state_ansatz ⊕ Poly(x[1:3]; deg = (degx+1):degq))
        # The metric and cap of a position-only metric also hold on the energy projection.
        metric_set = mproj || support == :q ? qset : mball ? ballset : domain
        even_mdeg = 2 * cld(mdeg, 2)
        metric_degree = mproj ? max(even_mdeg, 4) : mball ? even_mdeg : xdeg
        (w = w, U = state_ansatz ⊗ Homogeneous(w, 2), on = domain, xdegree = xdeg,
         metric_xdegree = mdeg == 0 ? 0 : metric_degree, metric_on = mdeg == 0 ? FreeSet() : metric_set)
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
            BLAS.set_num_threads(threads)
            set_attribute(m, "eps_abs", eps); set_attribute(m, "eps_rel", eps)
            set_attribute(m, "max_iters", get(params, :max_iters, 200_000))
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
    cap = get(params, :cap, 100)
    beta = get(params, :beta, nothing)
    defect_notes = ""
    if beta === nothing
        r = shifted_spectrum_bound(setup; optimizer, lo = get(params, :lo, 0.0),
                                   hi = get(params, :hi, 4.0 * k), cap,
                                   rtol = get(params, :rtol, 1e-3), atol = 1e-4, configure, margin_tol = mtol,
                                   cache = get(params, :cache, true))
    else
        warm_beta = get(params, :warm_beta, nothing)
        trial = if warm_beta === nothing
            shifted_feasibility(setup, beta; optimizer, cap, configure)
        else
            solver == :scs || error("warm_beta currently requires the SCS driver")
            ham_warm_shifted(P, params, setup, beta, warm_beta; optimizer, cap, configure)
        end
        check = has_values(trial.model) ? certificate_check(trial.model) : NamedTuple[]
        good = trial.solved && trial.margin > mtol && ham_check_values(check)
        bound = good ? beta - trial.margin / (2cap) : NaN
        if !good && k == 1 && trial.margin > mtol && !isempty(check)
            repaired = p8_shifted_defect_bound(P, trial.model, beta, trial.margin, cap, check)
            if repaired !== nothing
                bound = repaired.bound
                good = true
                defect_notes = "; rebuilt max residuals = $(repaired.residuals); uniform defects = $(repaired.defects)"
            end
        end
        @info "shifted trial" beta trial.status trial.margin bound check = repr(check) defect_notes
        r = (model = good ? trial.model : nothing, bound = bound,
             beta = beta, margin = trial.margin, lo = NaN, hi = NaN,
             history = [(beta = beta, status = trial.status, margin = trial.margin)])
    end
    total = time() - t0
    hist = join([@sprintf("%.5g:%s%s", h.beta, h.status == MOI.OPTIMAL ? "" : string(h.status) * ":",
                          isnan(h.margin) ? "NaN" : @sprintf("%.2e", h.margin)) for h in r.history], " ")
    m = r.model
    if m === nothing || (isempty(defect_notes) && !ham_check(m))
        return (problem = P.name, method = "aux", params = aux_paramstring(params), n = P.n, degree = P.degree,
                bound = NaN, status = "NO_CERTIFICATE", build_s = 0.0, solve_s = total, total_s = total,
                peak_gb = Sys.maxrss() / 2^30, n_psd_blocks = -1, max_block = -1, n_rows = -1,
                notes = "shifted: no numerically accepted certificate; trials " * hist)
    end
    chk = certificate_check(m)
    chkstr = join([@sprintf("%s res %.1e eig %.1e", c.name, c.max_residual, c.min_eig) for c in chk], ", ")
    st = stats(m)
    search = beta === nothing ?
        "bisection ($(length(r.history)) SDPs, $(count(h -> h.cached, r.history)) reused, bracket [$(round(r.lo, sigdigits = 6)), $(round(r.hi, sigdigits = 6))]): " :
        "fixed beta: "
    notes = "solver=$(solver); " * @sprintf("shifted k=%d sub=%s m=%d xdeg=%d degq=%d ball=%s proj=%s mball=%s mproj=%s cap=%s: β=%.6g margin=%.3e; ", k, sub,
                     info[:m], xdeg, info[:degq], string(useball), string(proj), string(mball), string(info[:mproj]),
                     string(get(params, :cap, 100)), r.beta, r.margin) *
            search * hist * "; check: " * chkstr * defect_notes
    row = aux_row(P, params, m, r.bound, st.build_s + st.lower_s, total - st.build_s - st.lower_s; notes)
    return merge(row, (status = string(termination_status(m)),))
end

# Embed the quadratic primal solution into the larger monomial and Gram bases.
# Both models start with the same P8 formulation and localisers.
function ham_warm_shifted(P, params, setup, beta, warm_beta; optimizer, cap, configure)
    low = lyapunov_hamiltonian(; k = 1, degx = 2, degz = 0, E = P.hamiltonian.E)
    lowsetup, _ = ham_shifted_setup(low, params)
    start = shifted_feasibility(lowsetup, warm_beta; optimizer = MosekTools.Optimizer, cap,
        configure = m -> begin
            set_attribute(m, "MSK_IPAR_NUM_THREADS", get(params, :threads, 8))
            set_time_limit_sec(m, Float64(get(params, :time_limit, 600.0)))
        end)
    @info "quadratic start" warm_beta start.status start.margin
    m, s, U, _, newton = AF._shifted_model(setup, beta; optimizer, cap, configure, smax = 1.0)
    cp = compile!(m)
    if start.solved && ham_check(start.model)
        old = compiled(start.model)
        old_scales = get(old.ir.options, :scales, zeros(Int, old.ir.nvars))
        ref = AF.AuxFunctionRef(AF.aux(start.model).functions[1])
        coeffs = coefficients(value(ref))
        fn = cp.ir.functions[U.f.id]
        d = zeros(length(cp.ir.dec))
        d[1] = 1.0
        for (j, coord) in enumerate(fn.coords)
            elem = AF.element_poly(fn.table, j)
            mon, coeff = only(elem.terms)
            d[coord] = get(coeffs, AF.indices(mon), 0.0) / Float64(coeff)
        end
        d[findfirst(==(:scalar), cp.ir.dec.kind)] = start.margin
        z = cp.H[:, 2:end] \ (d - Vector(cp.H[:, 1]))
        for (variable, v) in zip(cp.z, z)
            set_start_value(variable, v)
        end
        matched = 0
        for i in eachindex(cp.conditions)
            current = cp.ir.conditions[i]
            previous = old.ir.conditions[i]
            for (j, block) in enumerate(current.blocks)
                key(b) = (b.localiser, b.U === nothing)
                from = findfirst(b -> key(b) == key(block) && b.U === nothing, previous.blocks)
                (from === nothing || block.U !== nothing) && continue
                lower_block = previous.blocks[from]
                positions = Dict(AF.indices(m) => p for (p, m) in enumerate(lower_block.basis))
                undo_scale = [exp2(-sum(old_scales[i] for i in AF.indices(m); init = 0))
                              for m in lower_block.basis]
                Q = cp.conditions[i].grams[j]
                Qold = old.conditions[i].grams[from]
                for a in eachindex(block.basis), b in a:length(block.basis)
                    u = get(positions, AF.indices(block.basis[a]), 0)
                    v = get(positions, AF.indices(block.basis[b]), 0)
                    g = u == 0 || v == 0 ? 0.0 : value(AF._gram_entry(Qold, u, v)) * undo_scale[u] * undo_scale[v]
                    set_start_value(AF._gram_entry(Q, a, b), g)
                    matched += u != 0 && v != 0
                end
            end
        end
        @info "embedded SCS start" reduced = length(z) gram_entries = matched
    end
    AF._release!(start.model)
    optimize!(m)
    return AF._shifted_result(m, s, newton)
end

# Reassemble the coefficient identity including rows discarded by exact
# presolve. This check applies to the unadapted P8 matrix certificates.
function p8_matching_residual(c, z, grams)
    M = eltype(c.monos)
    residual = Dict(zip(c.monos, Float64.(c.A) * z))
    reducer = AF.ideal_reducer(c)
    work = AF.MonoWork()
    for (blk, Q) in zip(c.blocks, grams)
        g = blk.localiser == 0 ? ((AF.mono(M), 1.0),) : c.localisers[blk.localiser].terms
        for a in eachindex(blk.basis), b in a:length(blk.basis)
            entry = (a == b ? 1 : 2) * Q[a, b]
            base = AF.monomul(blk.basis[a], blk.basis[b], work)
            for (mon, gc) in g, (nf, coeff, _) in AF.nf_terms(reducer, AF.monomul(base, mon, work))
                AF.addto!(residual, nf, -entry * Float64(gc) * coeff)
            end
        end
    end
    return residual
end

# Convert the measured cone and matching errors into uniform defects on H=E.
function p8_shifted_defect_bound(P, m, beta, margin, cap, check)
    cp = compiled(m)
    radius_sq = Float64(P.hamiltonian.ball_R2)
    n = cp.ir.nstates
    wdim = cp.ir.nvars - n
    z = AF._zvalues(cp)
    scales = get(cp.ir.options, :scales, zeros(Int, cp.ir.nvars))
    # A monomial's maximum on a ball occurs at squared coordinates
    # proportional to its exponents.
    function monomial_max(exps, r2)
        d = sum(last, exps; init = 0)
        # The ball bounds the original variables x, while the IR uses y = 2^-scales x.
        return prod((r2 * e / d)^(e / 2) * exp2(-scales[j] * e) for (j, e) in exps; init = 1.0)
    end
    defects = Float64[]
    residuals = Float64[]
    for (i, (c, chk)) in enumerate(zip(cp.ir.conditions, check))
        (get(c.info, :orbit_gens, nothing) === nothing &&
         !any(b -> b.U !== nothing, c.blocks) && all(isempty, c.eqmults)) || return nothing
        res = p8_matching_residual(c, z, gram_values(m, i))
        push!(residuals, maximum(abs, values(res); init = 0.0))
        residual = 0.0
        for (mon, coeff) in res
            exps = AF.exponents(mon)
            residual += abs(coeff) * monomial_max([(j, e) for (j, e) in exps if j <= n], radius_sq) *
                        monomial_max([(j, e) for (j, e) in exps if j > n], 1.0)
        end
        gram = 0.0
        for blk in c.blocks
            weights = zeros(wdim)
            for mon in blk.basis
                exps = AF.exponents(mon)
                fibre = [(j, e) for (j, e) in exps if j > n]
                length(fibre) == 1 && only(fibre)[2] == 1 || return nothing
                weights[only(fibre)[1] - n] += monomial_max([(j, e) for (j, e) in exps if j <= n], radius_sq)^2
            end
            # The localisers are the enclosing ball or E - V(q). On H=E
            # both are nonnegative and bounded by radius_sq.
            gram += maximum(weights) * (blk.localiser == 0 ? 1.0 : radius_sq)
        end
        push!(defects, residual + max(0, -chk.min_eig) * gram)
    end
    mdef, cdef, sdef = defects
    mdef < 1 && sdef < margin || return nothing
    return (bound = beta - (margin - sdef) / (2 * (cap + cdef)), defects = defects, residuals = residuals)
end

# Tolerances for the numerical acceptance used by the P8 experiments.
ham_check_values(check) = all(c -> c.max_residual <= 1e-5 && c.min_eig >= -1e-7, check)
ham_check(m) = ham_check_values(certificate_check(m))

include(joinpath(@__DIR__, "p8_trace_search.jl"))

function run_aux(params::NamedTuple)
    kw = (; (k => v for (k, v) in pairs(problem_kwargs(params)) if !(k in SHIFTED_KEYS))...)
    P = lyapunov_hamiltonian(; kw...)
    if get(params, :formulation, :projective) == :shifted
        return aux_lyapunov_hamiltonian_shifted(P, params)
    end
    get(params, :formulation, :projective) == :trace && return aux_p8_trace(P, params)
    row, _ = aux_lyapunov_hamiltonian(P, params)
    return row
end
