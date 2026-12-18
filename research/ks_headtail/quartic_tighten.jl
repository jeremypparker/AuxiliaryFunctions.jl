# Tightest exactly-verified uniform quartic bounds for a few heads; also linear background J > l.
using Printf
import MosekTools
include(joinpath(@__DIR__, "QuarticHeadTail.jl"))
using .QuarticHeadTail
const QH = QuarticHeadTail
const RQ = Rational{BigInt}
io = open(joinpath(@__DIR__, "results", "quartic_tighten.md"), "w")
say(s) = (println(s); println(io, s); flush(io))
say("| l | J | K | U search | Ucert tried | margin t | verify | min pivot σ0 | verify s |")
say("|---:|---:|---:|---:|---:|---:|---|---:|---:|")
for (l, J, K, Us) in ((7, 7, 16, (38.8822, 38.8825, 38.883)), (6, 12, 18, (38.939, 38.94)), (7, 12, 19, (38.8822, 38.8825, 38.883)))
    r = QH.solve(; l, J, K, optimizer = MosekTools.Optimizer)
    for Uc in Us
        Ucq = RQ(round(BigInt, Uc * 10^4), 10^4)
        rm = QH.solve(; l, J, K, optimizer = MosekTools.Optimizer, Ufix = Float64(Ucq))
        tv = @elapsed v = QH.verify(rm, 4 // 49; Ucert = Ucq)
        say(@sprintf("| %d | %d | %d | %.6f | %s | %.2e | %s | %.2e | %.1f |", l, J, K, r.U, string(Ucq), rm.t, v.ok,
            get(v, :minpiv0, NaN), tv))
        v.ok && break
    end
end
close(io)
