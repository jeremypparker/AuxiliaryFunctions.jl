# Task 2: KS quartic head/tail experiment.   julia --project=test quartic_scan.jl [part]
# part = finite | uniform | all (default all). Results appended to results/quartic_scan_<part>.md
using Printf, LinearAlgebra
import MosekTools
include(joinpath(@__DIR__, "QuarticHeadTail.jl"))
using .QuarticHeadTail
const QH = QuarticHeadTail
const RQ = Rational{BigInt}

part = isempty(ARGS) ? "all" : ARGS[1]
mkpath(joinpath(@__DIR__, "results"))
io = open(joinpath(@__DIR__, "results", "quartic_scan_$(part).md"), "w")
say(s) = (println(s); println(io, s); flush(io))

# references from bench/results/SUMMARY.md (aux column) and quartic_dictionary runs
full4 = Dict(8 => 38.301541, 12 => 38.882122, 16 => 38.882129, 20 => 38.882129, 24 => 38.88213)
quad2 = Dict(8 => 107.40025, 12 => 110.281759, 16 => 110.29175, 20 => 110.2917, 24 => 110.29177)
retained(U, N) = (quad2[N] - U) / (quad2[N] - full4[N])

if part in ("finite", "all")
    say("## Finite truncation N = K (no tail): lifted head certificate vs full quartic SDP\n")
    say("| N | l | U lifted head | status | full quartic | quadratic | retained | Gram σ0 | rows | solve s |")
    say("|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for N in (8, 12, 16, 20, 24), l in (4, 5, 6)
        l <= N || continue
        r = QH.solve(; l, K = N, finite = true, optimizer = MosekTools.Optimizer)
        say(@sprintf("| %d | %d | %.6f | %s | %.6f | %.5f | %.4f | %d | %d | %.1f |", N, l, r.U, r.status, full4[N],
            quad2[N], retained(r.U, N), r.n0, r.nrows, r.time))
    end
end

if part in ("uniform", "all")
    say("\n## Uniform in N (every odd truncation N ≥ l; split K, band budget + tail diagonal dominance)\n")
    say("| l | K | U search | status | certified U (exact) | verify | min pivot σ0 | Gram σ0 | search s | margin solve s | verify s | retained vs N=24 |")
    say("|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for (l, K) in ((4, 8), (4, 16), (5, 10), (5, 16), (6, 12), (6, 16), (6, 20), (6, 24), (7, 16), (7, 20), (8, 16), (8, 24))
        r = QH.solve(; l, K, optimizer = MosekTools.Optimizer)
        if !(r.status in (QH.MOI.OPTIMAL, QH.MOI.SLOW_PROGRESS, QH.MOI.ALMOST_OPTIMAL)) || !(r.U < 1e4)
            say(@sprintf("| %d | %d | — | %s | — | — | — | %d | %.1f | — | — | — |", l, K, r.status, r.n0, r.time))
            continue
        end
        done = false
        for bump in (0.002, 0.01, 0.05, 0.25)
            Uc = ceil(r.U * 1000) / 1000 + bump
            Ucq = RQ(round(BigInt, Uc * 1000), 1000)
            rm = QH.solve(; l, K, optimizer = MosekTools.Optimizer, Ufix = Float64(Ucq))
            rm.status in (QH.MOI.OPTIMAL, QH.MOI.SLOW_PROGRESS, QH.MOI.ALMOST_OPTIMAL) || continue
            tv = @elapsed v = QH.verify(rm, 4 // 49; Ucert = Ucq)
            if v.ok
                say(@sprintf("| %d | %d | %.6f | %s | %s | ok | %.2e | %d | %.1f | %.1f | %.1f | %.4f |", l, K, r.U, r.status,
                    string(Ucq), v.minpiv0, r.n0, r.time, rm.time, tv, retained(Float64(Ucq), 24)))
                done = true
                break
            end
        end
        done || say(@sprintf("| %d | %d | %.6f | %s | — | FAILED | — | %d | %.1f | — | — | — |", l, K, r.U, r.status, r.n0, r.time))
    end
end
say(@sprintf("\nPeak RSS %.2f GB", Sys.maxrss() / 2^30))
close(io)
