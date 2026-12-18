# Task 1: uniform quadratic KS bounds by head/tail certificates.
#   julia --project=test research/ks_headtail/quadratic_scan.jl
# Writes research/ks_headtail/results/quadratic_scan.md
using LinearAlgebra, Printf
import MosekTools
include(joinpath(@__DIR__, "KSHeadTail.jl"))
using .KSHeadTail
const KH = KSHeadTail
mkpath(joinpath(@__DIR__, "results"))
out = IOBuffer()
say(s) = (println(s); println(out, s))

say("# KS quadratic head/tail scan (ν = 4/49)\n")
say("## Replay of the review's B10 certificate (Julia, exact)\n")
t = @elapsed r = KH.replay_B10()
say(@sprintf("B10: ok=%s  s=%.10f  min pivot=%.4g  replay %.3f s", r.ok, Float64(r.s), Float64(r.min_pivot), t))

say("\n## Finite truncations with no tail (family aE + Σ even w_j b_j, N = K = J): matches full SDP?\n")
say("| N | U (dictionary, Float) | full SDP (SUMMARY) |")
say("|---:|---:|---:|")
for (N, ref) in ((8, "107.40025"), (16, "110.29175"), (32, "110.29177"))
    s = KH.search_quadratic(; J = N, K = N, finite = true, optimizer = MosekTools.Optimizer)
    say(@sprintf("| %d | %.6f | %s |", N, s.U, ref))
end

say("\n## Uniform certificates (all odd N ≥ J and the PDE form limit)\n")
say("| J | K | search status | search U (Float) | exact min U for rounded θ | certified U | verify | search s | verify s |")
say("|---:|---:|---|---:|---:|---:|---|---:|---:|")
best = nothing
for (J, K) in ((4, 16), (8, 16), (8, 32), (12, 24), (12, 32), (16, 32), (16, 48), (24, 48), (24, 64), (24, 128), (24, 256),
               (32, 64), (32, 96))
    s = KH.search_quadratic(; J, K, optimizer = MosekTools.Optimizer)
    tv = @elapsed begin
        o = KH.rationalize_cert(4 // 49, s.a, s.w, K)
        v = o === nothing ? nothing : KH.verify_uniform(o[1])
    end
    if o === nothing
        say(@sprintf("| %d | %d | %s | %.6f | — | — | fail | %.2f | %.2f |", J, K, s.status, s.U, s.time, tv))
        continue
    end
    cert, Umin = o
    say(@sprintf("| %d | %d | %s | %.7f | %.7f | %s | %s | %.2f | %.2f |", J, K, s.status, s.U, Float64(Umin),
        string(cert.U), v.ok, s.time, tv))
    if v.ok && (best === nothing || cert.U < best.U)
        global best = cert
    end
end

say("\n## Orientation: same head SDP, dual (p equality rows) vs JuMP LMI (n(n+1)/2 rows)\n")
say("(primal capped at K = 128: an earlier run at K = 256 took 746 s and pushed this process to 16.5 GB RSS)\n")
say("| J | K | dual s | primal s | dual U | primal U | process peak RSS GB after |")
say("|---:|---:|---:|---:|---:|---:|---:|")
for (J, K) in ((24, 64), (24, 128))
    s1 = KH.search_quadratic(; J, K, optimizer = MosekTools.Optimizer)
    s2 = KH.search_quadratic(; J, K, optimizer = MosekTools.Optimizer, orientation = :primal)
    say(@sprintf("| %d | %d | %.2f | %.2f | %.7f | %.7f | %.2f |", J, K, s1.time, s2.time, s1.U, s2.U, Sys.maxrss() / 2^30))
end

say("\n## Cost against N for the best certificate (U = $(best.U), J = $(KH.bandwidth(best.w)), K = $(best.K))\n")
say("The exact proof is the same object for every N ≥ J: its replay time is independent of N.")
say("Column 'banded Float check' is an optional non-rigorous O(N·J²) LDL of the actual N-mode matrix.\n")
say("| N | exact proof replay s | proof alloc MB | banded Float check s | min pivot | Schur U needed | full SDP (SUMMARY) |")
say("|---:|---:|---:|---:|---:|---:|---|")
sdp = Dict(32 => "110.29177, 2.0 s, 0.97 GB", 64 => "110.29178, 0.6 s, 0.97 GB", 128 => "110.29177, 10.9 s, 1.73 GB",
    256 => "MEMORY_LIMIT (7.7 GB)", 512 => "MEMORY_LIMIT (7.9 GB)")
KH.verify_uniform(best)
for N in (32, 64, 128, 256, 512, 1024, 10_000, 100_000)
    al = @allocated(tp = @elapsed v = KH.verify_uniform(best))
    tb = @elapsed bc = KH.banded_float_check(N, best)
    say(@sprintf("| %d | %.3f | %.1f | %.3f | %.4g | %.7f | %s |", N, tp, al / 2^20, tb, bc.minpiv, bc.Uneeded,
        get(sdp, N, "")))
end
say(@sprintf("\nPeak RSS of this process: %.2f GB", Sys.maxrss() / 2^30))
say("\nBest certificate coefficients (exact rationals):")
say("a = $(best.a)")
for j in sort(collect(keys(best.w)))
    say("w[$j] = $(best.w[j])")
end
write(joinpath(@__DIR__, "results", "quadratic_scan.md"), String(take!(out)))
