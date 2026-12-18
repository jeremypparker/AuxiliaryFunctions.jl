# julia --project=test research/l96_local/run_fourier.jl 16,24,32 0,5,6,8,12,16
# Other modes: harmonics, verify, verify-defect. Append 'defect' to a numeric scan for x1sq.
include("FourierHead.jl")
using .FourierHead, Printf

function run(n, selection; defect = false, Ufix = nothing)
    head = selection isa Int ? FourierHead.unstable_head(n, selection) : selection
    elapsed = @elapsed sol = FourierHead.solve(n, head; defect, Ufix)
    @printf("n=%d head=%s defect=%s bound=%.9f status=%s Gram=%d/%d rows=%d solve=%.3fs total=%.3fs peak=%.3fGB t=%.3g\n",
            n, join(head,','), defect, sol.bound, sol.status, maximum(sol.sizes),
            sum(sol.sizes), sol.rows, sol.seconds, elapsed, Sys.maxrss()/1e9, get(sol,:t,NaN))
    flush(stdout)
    sol
end

function certify(n, head, U; defect = false)
    sol = run(n, head; defect, Ufix = U)
    isfinite(sol.bound) || return false
    elapsed = @elapsed replay = FourierHead.verify(sol, U)
    println("exact replay U=", U, " ok=", replay.ok, " seconds=", round(elapsed; digits=3),
            " detail=", haskey(replay,:pivots) ? minimum(replay.pivots) : replay.why)
    flush(stdout)
    replay.ok
end

function harmonic_head(n,k,band)
    modes = [j*k+r for j in 1:2 for r in -band:band]
    sort!(unique(vcat(0,mod.(modes,n),mod.(-modes,n))))
end

function main(args)
    if args == ["verify"]
        println("uniform rational comparison ", FourierHead.uniform_checks())
        for (n, pairs, U) in (
            (16, 5, 45018//1000), (16, 6, 44927//1000), (16, 8, 4490//100),
            (24, 5, 43877//1000), (24, 8, 43517//1000), (24, 12, 43295//1000),
            (32, 8, 45021//1000), (32, 16, 44906//1000),
        )
            @assert certify(n,pairs,U)
        end
        for (n,k,U) in ((16,5,44991//1000), (24,8,43706//1000), (32,10,45002//1000))
            @assert certify(n,harmonic_head(n,k,2),U)
        end
    elseif args == ["verify-defect"]
        @assert certify(16,6,249//1; defect=true)
    elseif args == ["harmonics"]
        for (n,k) in ((16,5),(24,8),(32,10)), band in 0:2
            run(n,harmonic_head(n,k,band))
        end
    else
        ns = parse.(Int,split(args[1],','))
        pair_counts = parse.(Int,split(args[2],','))
        defect = length(args) >= 3 && args[3] == "defect"
        for n in ns, h in pair_counts
            h <= fld(n,2) || continue
            run(n,h; defect)
            GC.gc()
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
