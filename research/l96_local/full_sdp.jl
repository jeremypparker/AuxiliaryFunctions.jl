# Full (global) SDP references through the package, for comparison with the local certificates.
#   julia --project=test research/l96_local/full_sdp.jl <observable> <degree> <n1,n2,...> [ansatz]
# ansatz = full (default) | energy  (V = a·Σx²/2 only, the explicit-completion family)
isdefined(Main, :AUX_COMMON_LOADED) || include(joinpath(@__DIR__, "..", "..", "examples", "auxfn", "common_aux.jl"))
include(joinpath(@__DIR__, "..", "..", "examples", "problems", "lorenz96.jl"))

"Package SDP with V restricted to a·E (E = Σ x_i²/2)."
function full_energy_only(n; observable = :x1sq, F = 8, threads = 4)
    P = lorenz96(; n, degree = 2, F, observable)
    m = aux_model((threads = threads,))
    x = state!(m, aux_dynamics(P))
    V = auxfunction!(m, :V, Span([to_known(sumsq(1:n; c = 1 // 2))]))
    @variable(m, B)
    condition!(m, B - to_known(P.observable) - Lie(V) >= 0; name = "time_average")
    @objective(m, Min, B)
    compile!(m); optimize!(m)
    (bound = aux_solved_ok(m) ? value(B) : NaN, status = string(termination_status(m)))
end

function full_sdp(n; observable = :x1sq, degree = 2, F = 8, threads = 4)
    P = lorenz96(; n, degree, F, observable)
    t = @elapsed (row, _) = aux_time_average(P, (n = n, degree = degree, threads = threads, time_limit = 3000.0))
    (bound = row.bound, status = row.status, seconds = t, peak_gb = row.peak_gb, max_block = row.max_block)
end

if abspath(PROGRAM_FILE) == @__FILE__
    obs = Symbol(ARGS[1]); deg = parse(Int, ARGS[2]); ns = parse.(Int, split(ARGS[3], ','))
    ans = length(ARGS) >= 4 ? ARGS[4] : "full"
    for n in ns
        if ans == "energy"
            r = full_energy_only(n; observable = obs)
            println("RESULT obs=$obs ansatz=energy n=$n bound=$(r.bound) status=$(r.status)")
        else
            r = full_sdp(n; observable = obs, degree = deg)
            println("RESULT obs=$obs degree=$deg n=$n bound=$(r.bound) status=$(r.status) seconds=$(round(r.seconds, digits=2)) peak_gb=$(round(r.peak_gb, digits=2)) max_block=$(r.max_block)")
        end
        flush(stdout)
    end
end
