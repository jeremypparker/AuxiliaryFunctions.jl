# One rung in a fresh process:  julia --project=bench bench/worker.jl <method> <problem> <params> <warmup|nowarm> <outfile>
# Includes examples/<method>/<problem>.jl, optionally runs a warm-up rung, then the rung,
# and writes repr(row) to <outfile>.
method, problem, pstr, warm, outfile = ARGS
params = eval(Meta.parse(pstr))
include(joinpath(@__DIR__, "driver_path.jl"))
script = driver_path(method, problem)
include(script)
runner = method == "naive" ? :run_naive : :run_aux
f = getfield(Main, runner)
if warm != "nowarm"
    wp = eval(Meta.parse(warm))
    try
        Base.invokelatest(f, merge(wp, (time_limit = 60.0,)))
    catch err
        @warn "warm-up failed" err
    end
    GC.gc()
end
row = try
    Base.invokelatest(f, params)
catch err
    bt = sprint(showerror, err)
    (problem = problem, method = method, params = pstr, n = -1, degree = -1, bound = NaN, status = "ERROR",
     build_s = NaN, solve_s = NaN, total_s = NaN, peak_gb = Sys.maxrss() / 2^30, n_psd_blocks = -1,
     max_block = -1, n_rows = -1, notes = first(replace(bt, '\n' => ' '), 300))
end
row = merge(row, (peak_gb = max(row.peak_gb, Sys.maxrss() / 2^30),))
# validity against reference values that every valid bound must respect
try
    # driver-only keys (aux LE drivers: ansatz, tangent, tol, ball, pweight, scale) are not constructor keywords
    kw = Base.structdiff(params, NamedTuple{(:time_limit, :threads, :lo, :hi, :rtol, :ansatz, :tangent, :tol, :ball, :pweight, :scale, :formulation, :sub, :xdeg, :cap, :proj, :mball, :solver, :eps, :metric_support, :beta, :rounds, :vdeg, :warm_beta, :max_iters, :seed_beta, :trace_target, :degq, :mproj, :nowarm, :cache, :ts, :ts_steps, :ts_unknowns, :nosym)})
    P = Base.invokelatest(getfield(Main, Symbol(problem)); kw...)
    msg = Base.invokelatest(ref_check, P, row.bound)
    isempty(msg) || (global row = merge(row, (notes = msg * "; " * row.notes,)))
catch err
    @warn "ref_check failed" err
end
open(outfile, "w") do io
    print(io, repr(row))
end
