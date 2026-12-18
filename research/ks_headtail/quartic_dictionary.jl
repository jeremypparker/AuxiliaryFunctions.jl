# Task 2, step 1: how much of the quadratic→quartic improvement does a head/totals dictionary keep,
# under ordinary global SOS (package Span path)?  julia --project=test quartic_dictionary.jl [N...]
using AuxiliaryFunctions, JuMP, MosekTools, Printf
const AF = AuxiliaryFunctions
include(joinpath(@__DIR__, "..", "..", "examples", "problems", "ks_galerkin.jl"))

function solve_dict(N, build; ν = 4 // 49)
    P = ks_galerkin(; N, ν)
    d = P.dynamics
    m = AuxModel(MosekTools.Optimizer)
    set_silent(m)
    set_attribute(m, "MSK_IPAR_NUM_THREADS", 4)
    x = state!(m, QuadraticDynamics(d.c, d.L, d.B; n = d.n))
    E = sum(x[i]^2 for i in 1:N) / 2
    V = auxfunction!(m, :V, build(x, E))
    @variable(m, B)
    Φ = E
    condition!(m, B - Φ - Lie(V) >= 0; name = "ta")
    @objective(m, Min, B)
    t = @elapsed (compile!(m); optimize!(m))
    st = termination_status(m)
    s = stats(m)
    return (U = value(B), st = st, t = t, block = s.max_block, nV = AF.ansatz_length(build(x, E)))
end

dicts = [
    ("quadratic Poly(1:2)", (x, E) -> Poly(x; deg = 1:2)),
    ("full quartic Poly(1:4)", (x, E) -> Poly(x; deg = 1:4)),
    ("all cubics + E²", (x, E) -> Poly(x; deg = 1:3) ⊕ Span(E^2)),
    ("quad + E² + E·b_j (all j)", (x, E) -> Poly(x; deg = 1:2) ⊕ Span(vcat([E^2], [E * x[j] for j in eachindex(x)]))),
]
for l in (2, 3, 4, 5, 6, 8)
    push!(dicts, ("quad + E²,E·b_j(all) + head cubics l=$l",
        (x, E) -> Poly(x; deg = 1:2) ⊕ Span(vcat([E^2], [E * x[j] for j in eachindex(x)])) ⊕ Poly(x[1:l]; deg = 3)))
    push!(dicts, ("HEAD l=$l: E,E²,E·b_{≤l}, Poly(z;1:3)",
        (x, E) -> Span(vcat([E, E^2], [E * x[j] for j in 1:l])) ⊕ Poly(x[1:l]; deg = 1:3)))
end

flt = get(ENV, "DICT_FILTER", "")
isempty(flt) || filter!(d -> occursin(flt, d[1]), dicts)
Ns = isempty(ARGS) ? [8, 12] : parse.(Int, ARGS)
mkpath(joinpath(@__DIR__, "results"))
io = open(joinpath(@__DIR__, "results", "quartic_dictionary_N$(join(Ns, "_"))$(isempty(flt) ? "" : "_" * filter(isletter, flt)).md"), "w")
say(s) = (println(s); println(io, s); flush(io))
say("| N | dictionary | #V | U | status | time s | max block |")
say("|---:|---|---:|---:|---|---:|---:|")
for N in Ns, (name, b) in dicts
    r = try
        solve_dict(N, b)
    catch e
        (U = NaN, st = sprint(showerror, e)[1:min(60, end)], t = NaN, block = 0, nV = 0)
    end
    say(@sprintf("| %d | %s | %d | %.6f | %s | %.1f | %d |", N, name, r.nV, r.U, r.st, r.t, r.block))
end
close(io)
