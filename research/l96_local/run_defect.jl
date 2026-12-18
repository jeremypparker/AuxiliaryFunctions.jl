# Task 1/3: defect observable x_1² (lattice site 0). Every bound is from an exactly replayed rational
# certificate (column `certified`); `sdp` is the floating-point optimum.
#   julia --project=test research/l96_local/run_defect.jl [section ...]
include(joinpath(@__DIR__, "models.jl"))

const OUT = joinpath(@__DIR__, "results")
mkpath(OUT)
const FULL_Q2 = Dict(8 => 174.67967, 16 => 316.23888, 32 => 550.42215, 64 => 1007.9904, 128 => 1896.4431)  # bench SUMMARY
const FULL_Q4 = Dict(4 => 82.636447, 5 => 84.882048, 6 => 93.327612, 8 => 127.72832, 12 => 177.33451, 16 => 223.83036)

function runrow(io, label, f, n; margins = (1e-7, 1e-6, 1e-5, 1e-4), kw...)
    m = f(n; kw...)
    t = @elapsed (s, r, mm) = LS.solve_certified(m.P; margins)
    sc = Float64(m.scale)
    blocks = join([length(B.basis) for B in s.prep.blocks], "+")
    cert = r.ok ? sc * Float64(r.obj) : NaN
    cpart = hasproperty(m, :c) && r.ok ? sc * Float64(r.z[m.c]) : NaN
    row = @sprintf("| %s | %d | %.5f | %s | %.4f | %s | %s | %s | %s | %.2f |", label, n, sc * s.opt,
                   r.ok ? @sprintf("%.5f", cert) : "replay failed", sc * s.opt / n,
                   isnan(cpart) ? "" : @sprintf("%.4f", cpart),
                   haskey(FULL_Q2, n) ? @sprintf("%.2f", FULL_Q2[n]) : "", haskey(FULL_Q4, n) ? @sprintf("%.2f", FULL_Q4[n]) : "",
                   blocks, t)
    println(io, row); flush(io); println(row); flush(stdout)
    (; s, r, m)
end
header(io, title) = (println(io, "\n### $title\n\n| model | n | sdp | certified (exact replay) | U/n | bulk c per site | full quad | full quartic | Gram blocks | s |\n|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"); flush(io))

sections = isempty(ARGS) ? ["head", "bulk", "sensor"] : ARGS
NS = (16, 64, 1024, 100_000)
open(joinpath(OUT, "defect_" * join(sections, "_") * ".md"), "w") do io
    if "head" in sections
        header(io, "V = aE + v(x_W): explicit completion of the exterior (review §B3)")
        for n in (16, 32, 128)
            runrow(io, "v = 0 (formula $(round(completion_baseline(n), digits = 5)))", defect_head, n; W = [0], vdeg = 0)
        end
        for vdeg in (1, 3), W in ([0], [-1, 0, 1], collect(-2:2)), n in NS
            runrow(io, "v deg $vdeg on $(length(W)) sites", defect_head, n; W, vdeg)
        end
    end
    if "bulk" in sections
        header(io, "Translation-invariant bulk (quadratic density, flux) + one exceptional head")
        for n in (16, 32, 64, 128, 1024, 100_000)
            runrow(io, "bulk = energy only, head lin on 5", defect_bulk_head, n; bulk = :energy, H = (-4, 3), Wh = collect(-2:2), hdeg = 1)
            for wb in (1, 3, 5)
                hw = wb + 1
                Wh = collect(-hw:hw)
                runrow(io, "bulk quad w=$wb, head lin on $(length(Wh))", defect_bulk_head, n; wb, bdeg = 2,
                       H = (-hw - 2, hw + 1), Wh, hdeg = 1)
            end
        end
    end
    if "sensor" in sections
        header(io, "Global energy sensor: V = n g(E/n) + Σ S^i v_b + v_h, head cap 2nε ≥ |y_head|² (quartic)")
        for n in (8, 16, 64, 1024, 100_000)
            runrow(io, "g quad, bulk quad w=1, head lin on 5, no cap", defect_sensor, n; wb = 1, bdeg = 2, Wh = collect(-2:2), hdeg = 1, gdeg = 2)
            runrow(io, "g quad, bulk quad w=1, head lin on 5, cap", defect_sensor, n; wb = 1, bdeg = 2, Wh = collect(-2:2), hdeg = 1, gdeg = 2, cap = true, margins = (1e-6, 1e-4))
            runrow(io, "g quad, bulk quad w=1, head quad on 5, cap", defect_sensor, n; wb = 1, bdeg = 2, Wh = collect(-2:2), hdeg = 2, gdeg = 2, cap = true, margins = (1e-6, 1e-4))
        end
    end
end
