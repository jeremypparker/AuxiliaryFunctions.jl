# Compile-only profile of one rung (no solve): build + passes + lowering time and peak memory.
#
#   julia --project=bench bench/profile_build.jl <problem> '<params NamedTuple>' [nolower]
#
# Prints one line per pass and a final line `PROFILE build=… passes=… lower=… peak_gb=…`.
include(joinpath(@__DIR__, "..", "examples", "auxfn", "common_aux.jl"))
problem, pstr = ARGS[1], ARGS[2]
dolower = !(length(ARGS) >= 3 && ARGS[3] == "nolower")
include(joinpath(@__DIR__, "..", "examples", "problems", problem * ".jl"))
params = eval(Meta.parse(pstr))
P = getfield(Main, Symbol(problem))(; params...)

function profile_model(P)
    m = aux_model((threads = 1,))
    x = state!(m, aux_dynamics(P))
    declare_symmetries!(m, P)
    V = auxfunction!(m, :V, aux_ansatz(P, x, 1:P.degree))
    @variable(m, B)
    Φ = to_known(P.observable)
    if P.direction == :upper
        condition!(m, B - Φ - Lie(V) >= 0; on = aux_set(P.sets.Ω), name = "time_average")
    else
        condition!(m, Φ + Lie(V) - B >= 0; on = aux_set(P.sets.Ω), name = "time_average")
    end
    return m
end

# warm up on a tiny instance of the same problem family
GC.gc()
t0 = time()
m = profile_model(P)
ir = compile_ir(m)
tc = time() - t0
for r in ir.log
    println(rpad(r.pass, 16), lpad(round(r.seconds; digits = 2), 8), " s  ", r.summary)
end
tl = NaN
if dolower
    t1 = time()
    AuxiliaryFunctions.lower!(m, ir)
    tl = time() - t1
end
passes = sum(r.seconds for r in ir.log; init = 0.0)
println("PROFILE build=", round(tc - passes; digits = 2), " passes=", round(passes; digits = 2), " lower=", round(tl; digits = 2),
    " peak_gb=", round(Sys.maxrss() / 2^30; digits = 2), " reduced=", AuxiliaryFunctions.nreduced(ir))
