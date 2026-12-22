# One timed worker per case and compiler configuration.
# julia --project=bench bench/top_kernel.jl l96 128 2 on chordal
# julia --project=bench bench/top_kernel.jl kolmo 4 4 off signed
# julia --project=bench bench/top_kernel.jl ks 8 4 on dense
# julia --project=bench bench/top_kernel.jl le 1 2 on signed
include(joinpath(@__DIR__, "..", "examples", "auxfn", "common_aux.jl"))
for name in ("lorenz96", "ks_galerkin", "kolmogorov")
    include(joinpath(@__DIR__, "..", "examples", "problems", name * ".jl"))
end
include(joinpath(@__DIR__, "..", "examples", "auxfn", "lyapunov_sum.jl"))

function benchmark_model(problem, n, d, active, mode)
    m = aux_model((; threads = 1, time_limit = 240))
    AF.aux(m).options[:top_kernel] = active
    @variable(m, b)
    if problem == "le"
        P = lyapunov_sum(; system = :lorenz, k = n, degx = d, degz = 2)
        x = state!(m, PolyDynamics([to_known(fi) for fi in P.dynamics.f[P.fibre.x_idx]]))
        z = fibre!(m, Compound(x, n); domain = ProjectiveSphere())
        foreach(g -> symmetry!(m, g), le_symmetries(P))
        V = auxfunction!(m, :V, Poly(x; deg = 0:d) ⊗ Homogeneous(z, 2) / q(z))
        Z = Set(P.fibre.z_idx)
        eqs = [to_known(h) for h in P.sets.Ω.eq if !any(term -> any(in(Z), first(term)), h)]
        S = BasicSet(to_known.(P.sets.Ω.ineq)...; eqs) × fibre_domain(z)
        condition!(m, b - growth(z) - Lie(V) >= 0; on = S)
        @objective(m, Min, b)
    else
        P = problem == "l96" ? lorenz96(; n, degree = d, observable = :x1sq) :
            problem == "cyclic" ? lorenz96(; n, degree = d, observable = :energy) :
            problem == "ks" ? ks_galerkin(; N = n, degree = d) :
            problem == "kolmo" ? kolmogorov(; kx = n, ky = d) : error("unknown problem")
        x = state!(m, aux_dynamics(P))
        mode == "signed" && declare_symmetries!(m, P)
        V = auxfunction!(m, :V, Poly(x; deg = 1:P.degree))
        expr = b - to_known(P.observable) - Lie(V)
        condition!(m, (P.direction == :upper ? expr : -expr) >= 0; on = aux_set(P.sets.Ω))
        set_objective(m, P.direction == :upper ? MOI.MIN_SENSE : MOI.MAX_SENSE, b)
        mode == "chordal" && set_passes!(m, with_term_sparsity(nothing, (; ts = :chordal)))
    end
    return m
end

function phases(problem, n, d, active, mode; print_progress = true)
    m = benchmark_model(problem, n, d, active, mode)
    show_phase(args...) = print_progress && (println(join(args, ',')); flush(stdout))
    p = AF.aux(m)
    ir = nothing
    build = @elapsed begin
        M = AF.PackedMono{AF.choose_width(p)}
        ir = try
            AF.build_ir(p, Rational{Int}, M; top_kernel = active)
        catch e
            e isa OverflowError || e isa InexactError || rethrow()
            AF.build_ir(p, Rational{BigInt}, M; top_kernel = active)
        end
    end
    tk = ir.options[:top_kernel]
    show_phase("build", build, tk.seconds, tk.before, tk.after, tk.status)
    passes = @elapsed AF.run_passes!(ir, something(p.passes, default_passes()))
    show_phase("passes", passes, AF.nreduced(ir))
    lowering = @elapsed begin
        _, _, lowered, _ = AF.lower!(m, ir)
        AF.post_lower!(m, ir, lowered)
    end
    show_phase("lower", lowering, maximum((AF.blocksize(b) for c in ir.conditions for b in c.blocks); init = 0))
    solve = @elapsed optimize!(m; ignore_optimize_hook = true)
    show_phase("solve", solve, Sys.maxrss() / 2^30, termination_status(m),
               aux_solved_ok(m) ? objective_value(m) : NaN)
end

BLAS.set_num_threads(1)
length(ARGS) % 5 == 0 || error("expected five arguments per case")
seen = Set{Tuple{String,String,Bool}}()
for k in 1:5:length(ARGS)
    problem, ns, ds, toggle, mode = ARGS[k:k+4]
    n, d = parse.(Int, (ns, ds))
    active = toggle == "on"
    key = (problem, mode, active)
    if !(key in seen)
        warm = problem == "kolmo" ? (1, 4) : problem == "ks" ? (4, 4) :
               problem == "le" ? (1, 2) : (12, 2)
        phases(problem, warm..., active, mode; print_progress = false)
        push!(seen, key)
    end
    GC.gc()
    println("case,", join(ARGS[k:k+4], ',')); flush(stdout)
    phases(problem, n, d, active, mode)
end
