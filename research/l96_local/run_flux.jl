# Task 2: spatial flux certificates for spatially averaged observables, and ring replay.
#   julia --project=test research/l96_local/run_flux.jl
include(joinpath(@__DIR__, "ring.jl"))
const OUT = joinpath(@__DIR__, "results"); mkpath(OUT)

function frow(io, name, f, phi; margins = (1e-7, 1e-6, 1e-5, 1e-4), kw...)
    m = f(phi; kw...)
    tp = @elapsed prep = LS.prepare(m.P; verbose = false)
    t = @elapsed (s, r, mm) = LS.solve_certified(m.P; margins)
    sc = Float64(m.scale)
    row = @sprintf("| %s | %s | %d | %d | %s | %.6f | %s | %.2f |", name, string(NamedTuple(kw)), LS.nvars(m.P.M),
                   length(s.prep.free), join([length(B.basis) for B in s.prep.blocks], "+"), sc * s.opt,
                   r.ok ? @sprintf("%.6f", sc * Float64(r.obj)) : "(no exact replay; numerical only)", tp + t)
    println(io, row); flush(io); println(row); flush(stdout)
    (; m, s, r)
end

open(joinpath(OUT, "flux.md"), "w") do io
    println(io, "| observable | window / degrees | decision vars | free after exact elimination | Gram blocks | sdp | certified (exact replay) | s |\n|---|---|---:|---:|---|---:|---:|---:|")
    frow(io, "energy", flux_cert, phi_energy(); w = 1, vdeg = 2)
    frow(io, "energy", flux_cert, phi_energy(); w = 3, vdeg = 3)
    best = nothing
    for w in 1:8
        x = frow(io, "diffsq", flux_cert, phi_diffsq(); w, vdeg = 2)
        w == 1 && (best = x)
    end
    for w in 1:5
        frow(io, "diffsq", flux_cert, phi_diffsq(); w, vdeg = 3)
    end
    for w in 1:3
        frow(io, "diffsq", flux_cert, phi_diffsq(); w, vdeg = 4)
    end
    for (w, gdeg) in ((1, 2), (3, 2), (1, 3))
        frow(io, "diffsq + energy sensor", flux_sensor_cert, phi_diffsq(); w, vdeg = 2, gdeg)
    end
    for (w, vdeg, A, hw) in ((1, 2, 1, 3), (3, 2, 3, 4), (2, 3, 2, 3), (3, 3, 3, 4))
        frow(io, "diffsq + mean-field sensors", flux_mf_cert, phi_diffsq(); w, vdeg, A, hw, jdeg = vdeg + 1)
    end

    # ---- ring replay of the w = 1 quadratic certificate
    println(io, "\n### Ring replay of the diffsq w=1 certificate (U = $(Float64(best.m.scale * best.r.obj)))\n")
    println(io, "| n | method | result | s |\n|---:|---|---|---:|")
    z = best.r.z
    for n in (16, 64, 256, 1024, 4096)
        t = @elapsed ok = replay_flux_ring(best.m, z, n)
        println(io, "| $n | exact coefficient identity (problem-format Lie) | $(ok ? "identity holds" : "FAILED") | $(round(t, digits = 2)) |"); flush(io)
    end
    for n in (10_000, 100_000)
        t = @elapsed d = replay_flux_points(best.m, z, n; npts = 2)
        println(io, "| $n | exact rational evaluation at 2 random integer points (Schwartz–Zippel) | max defect $(Float64(d)) | $(round(t, digits = 2)) |"); flush(io)
    end
end
