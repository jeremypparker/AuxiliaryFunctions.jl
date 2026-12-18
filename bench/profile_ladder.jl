# Compile-only (build + passes + lowering, no solve) profiles of several rungs, each in a fresh
# process with a memory guard. Appends one line per rung to bench/results/profiles/compile_profile.csv.
#
#   julia --project=bench bench/profile_ladder.jl <tag> <problem> '<params>' ['<params>' ...] [--mem 7]
include(joinpath(@__DIR__, "run.jl"))      # proc_mem_gb, JULIA

function profile_rung(tag, problem, pstr; memgb = 7.0, wall = 1800.0)
    log = tempname()
    cmd = `$JULIA --project=$(@__DIR__) --startup-file=no $(joinpath(@__DIR__, "profile_build.jl")) $problem $pstr`
    proc = run(pipeline(cmd; stdout = log, stderr = log), wait = false)
    pid = getpid(proc); peak = 0.0; killed = ""; t0 = time()
    while process_running(proc)
        sleep(1.0)
        m = proc_mem_gb(pid); peak = max(peak, m)
        m > memgb && (killed = "MEMORY_LIMIT"; kill(proc); break)
        time() - t0 > wall && (killed = "TIME_LIMIT"; kill(proc); break)
    end
    wait(proc)
    out = read(log, String)
    mt = match(r"PROFILE build=(\S+) passes=(\S+) lower=(\S+) peak_gb=(\S+) reduced=(\S+)", out)
    canc = match(r"Cancellation\s+(\S+) s", out)
    line = mt === nothing ?
        "$tag,$problem,\"$pstr\",$(killed == "" ? "ERROR" : killed),,,,,$(round(peak; digits = 2)),$(round(time() - t0; digits = 1))" :
        "$tag,$problem,\"$pstr\",ok,$(mt[1]),$(mt[2]),$(canc === nothing ? "" : canc[1]),$(mt[3]),$(max(parse(Float64, mt[4]), round(peak; digits = 2))),$(round(time() - t0; digits = 1))"
    println(line); flush(stdout)
    path = joinpath(@__DIR__, "results", "profiles", "compile_profile.csv")
    isfile(path) || write(path, "tag,problem,params,status,build_s,passes_s,cancellation_s,lower_s,peak_gb,wall_s\n")
    open(io -> println(io, line), path, "a")
end

if abspath(PROGRAM_FILE) == @__FILE__
    args = copy(ARGS)
    memgb = 7.0
    i = findfirst(==("--mem"), args)
    if i !== nothing
        memgb = parse(Float64, args[i+1]); deleteat!(args, i:i+1)
    end
    tag, problem = args[1], args[2]
    for p in args[3:end]
        profile_rung(tag, problem, p; memgb)
    end
end
