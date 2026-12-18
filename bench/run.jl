# Benchmark harness.
#
#   julia --project=bench bench/run.jl [labels or problems...] [--method naive|auxfn|both]  (aux = alias of auxfn)
#         [--limit 600] [--mem 8] [--threads 8] [--from <params substring>] [--summary-only]
#         [--keep-going]   (continue past numerical failures; still stop on time/memory kills)
#         [--no-warmup]    (skip the separate warm-up solve inside each worker)
#
# Every rung runs in a fresh subprocess (bench/worker.jl) with a wall-clock limit and a
# memory guard (polls the working set, kills above --mem GB). A ladder stops after the
# first rung that fails (no reliable bound), times out or is killed. Rows are appended to
# bench/results/<problem>.csv; bench/results/SUMMARY.md is regenerated at the end.
using Printf, Dates

include(joinpath(@__DIR__, "ladders.jl"))
include(joinpath(@__DIR__, "driver_path.jl"))

const JULIA = Base.julia_cmd()
const RESULTS = joinpath(@__DIR__, "results")
const COLS = [:problem, :method, :params, :n, :degree, :bound, :status, :build_s, :solve_s, :total_s,
              :peak_gb, :n_psd_blocks, :max_block, :n_rows, :notes, :label, :timestamp]

function parse_args(args)
    opts = Dict{String,Any}("method" => "both", "limit" => 600.0, "mem" => 8.0, "threads" => 8,
                            "from" => "", "summary-only" => false, "keep-going" => false)
    sel = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a in ("--summary-only", "--keep-going", "--no-warmup")
            opts[a[3:end]] = true
        elseif startswith(a, "--")
            k = a[3:end]; v = args[i+1]; i += 1
            opts[k] = k in ("limit", "mem") ? parse(Float64, v) : k == "threads" ? parse(Int, v) : v
        else
            push!(sel, a)
        end
        i += 1
    end
    sel, opts
end

"""Peak resident memory of a worker process in GiB."""
function proc_mem_gb(pid)
    if Sys.iswindows()
        # PROCESS_MEMORY_COUNTERS starts with two DWORDs, then eight SIZE_Ts.
        # Query the child directly. tasklist can be blocked by the Windows sandbox.
        h = ccall((:OpenProcess, "kernel32"), stdcall, Ptr{Cvoid}, (UInt32, Int32, UInt32),
                  0x00001000, 0, pid)
        h == C_NULL && return nothing
        try
            header_words = 8 ÷ sizeof(UInt)
            counters = zeros(UInt, header_words + 8)
            counters[1] = sizeof(counters)
            ok = ccall((:K32GetProcessMemoryInfo, "kernel32"), stdcall, Int32,
                       (Ptr{Cvoid}, Ptr{UInt}, UInt32), h, counters, sizeof(counters))
            return iszero(ok) ? nothing : counters[header_words + 1] / 2^30
        finally
            ccall((:CloseHandle, "kernel32"), stdcall, Int32, (Ptr{Cvoid},), h)
        end
    end
    path = "/proc/$pid/status"
    for line in eachline(path)
        startswith(line, "VmHWM:") && return parse(Float64, split(line)[2]) / 2^20
    end
    return nothing
end

csvfield(x) = begin
    s = x isa AbstractFloat ? (isnan(x) ? "NaN" : repr(x)) : string(x)
    occursin(r"[,\"\n]", s) ? "\"" * replace(replace(s, "\"" => "\"\""), "\n" => " ") * "\"" : s
end

function append_row(row, label)
    mkpath(RESULTS)
    path = joinpath(RESULTS, row.problem * ".csv")
    full = merge(row, (label = label, timestamp = string(now())))
    new = !isfile(path)
    open(path, "a") do io
        new && println(io, join(string.(COLS), ","))
        println(io, join((csvfield(getfield(full, c)) for c in COLS), ","))
    end
end

pstring(p) = join(["$(k)=$(v)" for (k, v) in pairs(p)], ",")

function run_rung(method, problem, label, params, warm; limit, memgb, threads)
    tmp = tempname() * ".row"
    rp = merge(params, (time_limit = Float64(limit), threads = threads))
    cmd = `$JULIA --project=$(@__DIR__) --startup-file=no $(joinpath(@__DIR__, "worker.jl")) $method $problem $(repr(rp)) $warm $tmp`
    log = joinpath(RESULTS, "logs"); mkpath(log)
    suffix = replace(pstring(params), r"[^\w=,]" => "")
    if length(suffix) > 72    # leave room for the Windows checkout path
        suffix = first(suffix, 55) * "_" * string(hash(pstring(params)); base = 16)
    end
    logfile = joinpath(log, "$(label)_$(method)_$(suffix).log")
    t0 = time()
    proc = open(logfile, "w") do logio
        run(pipeline(cmd; stdout = logio, stderr = logio), wait = false)
    end
    pid = getpid(proc)
    peak = 0.0; killed = ""
    wall = 1.25limit + 120      # MOSEK gets `limit`; the wall kill also covers model building and warm-up
    while process_running(proc)
        sleep(0.25)
        process_running(proc) || break
        m = try
            proc_mem_gb(pid)
        catch err
            err isa SystemError || err isa Base.IOError || rethrow()
            nothing
        end
        if m === nothing
            process_running(proc) || break
            killed = "MEMORY_MONITOR_ERROR"; kill(proc); break
        end
        peak = max(peak, m)
        if m > memgb
            killed = "MEMORY_LIMIT"; kill(proc); break
        elseif time() - t0 > wall
            killed = "TIME_LIMIT_WALL"; kill(proc); break
        end
    end
    wait(proc)
    el = time() - t0
    if killed == "" && isfile(tmp)
        row = eval(Meta.parse(read(tmp, String)))
        rm(tmp; force = true)
        row = merge(row, (peak_gb = max(row.peak_gb, peak),))
        if row.peak_gb > memgb
            row = merge(row, (status = "MEMORY_LIMIT", bound = NaN,
                              notes = "worker exceeded $(memgb) GiB between memory checks"))
        end
    else
        st = killed == "" ? "ERROR" : killed
        tail = isfile(logfile) ? last(read(logfile, String), 300) : ""
        row = (problem = problem, method = method, params = pstring(params), n = -1, degree = get(params, :degree, -1),
               bound = NaN, status = st, build_s = NaN, solve_s = NaN, total_s = el, peak_gb = peak,
               n_psd_blocks = -1, max_block = -1, n_rows = -1,
               notes = st == "ERROR" ? replace(tail, r"\s+" => " ") : "killed after $(round(el; digits = 1)) s, peak $(round(peak; digits = 2)) GB")
    end
    row
end

isgood(row) = row.status in ("OPTIMAL", "ALMOST_OPTIMAL", "SCREENED_FEASIBLE") && !isnan(row.bound) && !occursin("REF-VIOLATION", string(row.notes))

function run_ladder(problem, label, rungs, method; limit, memgb, threads, from = "", keep_going = false, no_warmup = false)
    script = driver_path(method, problem)
    isfile(script) || (println("skip $label/$method: no $(script)"); return)
    started = from == ""
    for (i, p) in enumerate(rungs)
        started = started || occursin(from, pstring(p))
        started || continue
        warm = no_warmup || get(p, :nowarm, false) ? "nowarm" : repr(merge(rungs[1], (threads = threads,)))
        println(@sprintf("[%s] %-14s %-6s %-40s ...", Dates.format(now(), "HH:MM:SS"), label, method, pstring(p))); flush(stdout)
        row = run_rung(method, problem, label, p, warm; limit, memgb, threads)
        append_row(row, label)
        println(@sprintf("    -> %s bound=%.10g total=%.2fs peak=%.2fGB blocks=%d max=%d rows=%d", row.status, row.bound,
                         row.total_s, row.peak_gb, row.n_psd_blocks, row.max_block, row.n_rows)); flush(stdout)
        killed = row.status in ("TIME_LIMIT_WALL", "MEMORY_LIMIT", "MEMORY_MONITOR_ERROR", "TIME_LIMIT")
        if !isgood(row) && (killed || !keep_going)
            println("    ladder $label/$method stops: $(row.status)"); break
        end
    end
end

include(joinpath(@__DIR__, "summary.jl"))

function main(args)
    sel, o = parse_args(args)
    if !o["summary-only"]
        methods = o["method"] == "both" ? ["naive", "auxfn"] : [method_dir(o["method"])]
        for (problem, label, rungs) in LADDERS
            isempty(sel) || label in sel || problem in sel || continue
            for m in methods
                run_ladder(problem, label, rungs, m; limit = o["limit"], memgb = o["mem"], threads = o["threads"], from = o["from"], keep_going = o["keep-going"], no_warmup = get(o, "no-warmup", false))
            end
        end
    end
    write_summary()
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
