# Exact ring replays at large n (coefficient identities with the problem-format Lie derivative).
include(joinpath(@__DIR__, "ring.jl"))
open(joinpath(@__DIR__, "results", "replay_large.md"), "w") do io
    println(io, "| certificate | n | certified bound | identity check | s |\n|---|---:|---:|---|---:|")
    fc = flux_cert(phi_diffsq(); w = 1, vdeg = 2)
    s, r, _ = LS.solve_certified(fc.P)
    for n in (100_000,)
        t = @elapsed ok = replay_flux_ring(fc, r.z, n)
        println(io, "| diffsq flux w=1 (window Gram 5×5, exact PSD $(r.ok)) | $n | $(Float64(fc.scale * r.obj)) | $(ok ? "exact identity holds" : "FAILED") | $(round(t, digits = 1)) |"); flush(io)
    end
    for n in (16, 1024, 100_000)
        m = defect_bulk_head(n; wb = 5, bdeg = 2, H = (-8, 7), Wh = collect(-6:6), hdeg = 1)
        s, r, _ = LS.solve_certified(m.P)
        t = @elapsed ok = replay_defect_ring(m, r.z, n)
        println(io, "| x1² bulk quad w=5 + head (Grams $(join([length(B.basis) for B in s.prep.blocks], "+")), exact PSD $(r.ok)) | $n | $(Float64(m.scale * r.obj)) | $(ok ? "exact identity holds" : "FAILED") | $(round(t, digits = 1)) |"); flush(io)
    end
end
