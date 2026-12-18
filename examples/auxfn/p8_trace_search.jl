
# P8 trace threshold experiment, invoked through bench/run.jl.
function p8_trace_setup(P; energy_matrix, vdeg)
    qset = BasicSet(P.hamiltonian.E - to_known(P.hamiltonian.V))
    energy = BasicSet(; eqs = [to_known(P.sets.Ω.eq[1])])
    return m -> begin
        x = state!(m, PolyDynamics([to_known(fi) for fi in P.fibre.f]))
        w = fibre!(m, Tangent(x))
        set_passes!(m, AbstractPass[CheckSymmetry(), IdealReduce(), Cancellation(), GramBasis(),
                                    SymmetryBlocks(), SignBlocks(), Scaling(scales = zeros(Int, 12))])
        (w = w, Z = Poly(x[1:3]; deg = 0:2), tau = Poly(x[1:3]; deg = 0:2),
         v = vdeg == 0 ? nothing : Poly(x; deg = 1:vdeg),
         on = energy_matrix ? energy : qset, scalar_on = energy_matrix || vdeg > 0 ? energy : qset,
         metric_on = BasicSet(to_known(P.sets.Ω.ineq[1])), metric_xdegree = 2,
         Z_on = qset, xdegree = 4, scalar_xdegree = max(vdeg + 2, 4))
    end
end

# Initialize the trace search with a metric that already controls the largest
# instantaneous growth rate at every point on the energy surface.
function p8_trace_seed(P, beta, configure)
    low = lyapunov_hamiltonian(; k = 1, degx = 2, degz = 0, E = P.hamiltonian.E)
    setup, _ = ham_shifted_setup(low, (mball = true,))
    r = shifted_feasibility(setup, beta; optimizer = MosekTools.Optimizer, configure,
                            cap = 30, smax = 0.1)
    check = JuMP.has_values(r.model) ? certificate_check(r.model) : NamedTuple[]
    @info "quadratic shifted seed" beta r.status r.margin check = repr(check)
    if !(r.solved && r.margin > 0 && ham_check_values(check))
        AF._release!(r.model)
        return nothing
    end
    ref = AF.AuxFunctionRef(AF.aux(r.model).functions[1])
    entries = [Tuple{Float64,Vector{Int}}[] for i in 1:6, j in 1:6]
    for (idx, c) in coefficients(value(ref))
        a, b = idx[end-1] - 6, idx[end] - 6
        push!(entries[a, b], (AF._dyadic(a == b ? c : c / 2, 28), idx[1:end-2]))
        a == b || push!(entries[b, a], last(entries[a, b]))
    end
    AF._release!(r.model)
    return map(AF.polynomial, entries)
end

function aux_p8_trace(P, params)
    t0 = time()
    k = P.params.k
    configure = m -> begin
        set_attribute(m, "MSK_IPAR_NUM_THREADS", get(params, :threads, 8))
        set_time_limit_sec(m, Float64(get(params, :time_limit, 600.0)))
    end
    opt = (; optimizer = MosekTools.Optimizer, configure, bits = 28, residual_tol = 1e-5)
    degree = P.params.degx
    vdeg = get(params, :vdeg, 0)
    rounds = get(params, :rounds, 5)
    setup0 = p8_trace_setup(P; energy_matrix = false, vdeg)
    metric = Matrix(Diagonal([7, 7, 7, 1, 1, 1]))
    best = nothing
    history = String[]
    valid(r) = r.solved && ham_check_values(r.check)
    function record(r, label)
        chk = isempty(r.check) ? "" : join([@sprintf("%s res %.2e eig %.2e", c.name, c.max_residual, c.min_eig)
                                            for c in r.check], ", ")
        entry = "$label $(r.status) value=$(r.bound) [$chk]"
        println(entry); flush(stdout)
        push!(history, entry)
        if valid(r) && (best === nothing || r.bound < best.bound)
            st = stats(r.model)
            best = aux_row(P, params, r.model, r.bound, st.build_s + st.lower_s, 0.0)
        end
        AF._release!(r.model)
    end
    seed_beta = get(params, :seed_beta, nothing)
    target = get(params, :trace_target, nothing)
    seed = seed_beta === nothing ? nothing : p8_trace_seed(P, seed_beta, configure)
    phases = seed !== nothing ? (degree,) : degree == 0 ? (0,) : (0, degree)
    for d in phases
        setup = d == 0 ? setup0 : p8_trace_setup(P; energy_matrix = true, vdeg)
        reference = metric
        if seed !== nothing
            metric = seed
            reference = [get(p.p.terms, AF.mono(AF.KMono), zero(AF.QQ)) for p in seed]
        end
        for i in 0:(d == 0 && degree > 0 ? 2 : rounds)
            r = trace_threshold_bound(setup, k, metric; opt..., reference, target = i == 0 ? target : nothing)
            ok = valid(r)
            record(r, "d=$d round=$i fixed")
            (!ok || i == rounds) && break
            # Rounding the frozen solution can leave Z infinitesimally outside
            # its cone. An explicit diagonal pad allows the next SDP to recheck it.
            Z = r.Z + Matrix(1//100000 * I, 6, 6)
            ansatz = d == 0 ? Span(1) : Poly([AF.AuxVar(j, "") for j in 1:6]; deg = d)
            step = trace_threshold_bound(setup, k, metric; opt..., reference, metric_ansatz = ansatz,
                                         frozen = (Z = Z, tau = r.tau), metric_ceiling = 20)
            ok = valid(step)
            record(step, "d=$d round=$i metric")
            ok || break
            metric = step.metric
            d == 0 && (reference = metric)
        end
    end
    total = time() - t0
    if best === nothing
        return (problem = P.name, method = "aux", params = aux_paramstring(params), n = P.n, degree = P.degree,
                bound = NaN, status = "NO_CERTIFICATE", build_s = NaN, solve_s = NaN, total_s = total,
                peak_gb = Sys.maxrss() / 2^30, n_psd_blocks = -1, max_block = -1, n_rows = -1,
                notes = join(history, "; "))
    end
    return merge(best, (solve_s = total - best.build_s, total_s = total,
                        notes = best.notes * "; " * join(history, "; ")))
end
