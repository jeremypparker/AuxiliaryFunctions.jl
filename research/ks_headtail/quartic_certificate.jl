# Produce (julia quartic_certificate.jl make l J K Ucert) or replay (julia quartic_certificate.jl replay file)
# a stored uniform quartic KS certificate. The stored file holds the Float64 solver output verbatim; the
# replay rationalises it and runs the exact verification (no solver needed).
using Printf
include(joinpath(@__DIR__, "QuarticHeadTail.jl"))
using .QuarticHeadTail
const QH = QuarticHeadTail
const RQ = Rational{BigInt}

function dump_sol(path, sol, Ucert)
    open(path, "w") do io
        println(io, "# uniform quartic KS certificate (ν = 4/49); replay: julia quartic_certificate.jl replay <this file>")
        println(io, "Ucert = ", repr(Ucert))
        println(io, "sol = (l = $(sol.l), K = $(sol.K), J = $(sol.J), finite = false,")
        for f in (:a, :c, :e, :P, :μ, :w, :τ, :G0, :G1, :G2)
            println(io, "  $f = ", repr(getfield(sol, f)), ",")
        end
        println(io, ")")
    end
end

if ARGS[1] == "make"
    import MosekTools
    l, J, K = parse.(Int, ARGS[2:4])
    Ucert = RQ(parse(BigInt, ARGS[5]), parse(BigInt, ARGS[6]))
    sol0 = QH.solve(; l, J, K, optimizer = MosekTools.Optimizer, Ufix = Float64(Ucert))
    v = QH.verify(sol0, 4 // 49; Ucert)
    println(v)
    v.ok || error("did not verify")
    dump_sol(joinpath(@__DIR__, "results", "cert_quartic_l$(l)_J$(J)_K$(K).jl"), sol0, Ucert)
else
    include(abspath(ARGS[2]))
    t = @elapsed v = QH.verify(sol, 4 // 49; Ucert)
    println(v)
    @printf("exact replay %.1f s: mean energy ≤ %s ≈ %.6f for every odd truncation N ≥ %d\n", t, string(Ucert),
        Float64(Ucert), sol.l)
end
