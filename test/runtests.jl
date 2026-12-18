using Test

"Include a test file in its own module (examples/problems/common.jl defines names like `lie`)."
function include_isolated(path)
    m = Module(Symbol(basename(path)))
    Core.eval(m, :(include(p) = Base.include($m, p)))
    Core.eval(m, :(using Test))
    Base.include(m, path)
end

@testset "AuxiliaryFunctions" begin
    for f in ("test_core.jl", "test_dynamics.jl", "test_model.jl", "test_lowering.jl", "test_symmetry_blocks.jl",
              "test_fibres.jl", "test_period.jl", "test_wedderburn.jl", "test_orbit_build.jl", "test_integration.jl", "test_soundness.jl",
              "test_ks_headtail.jl", "test_ks_quartic_headtail.jl", "test_kolmo_headtail.jl",
              "test_shifted.jl", "test_trace_threshold.jl")
        include_isolated(joinpath(@__DIR__, f))
    end
    if get(ENV, "AUX_SKIP_E2E", "0") != "1"
        @testset "e2e" begin
            for f in sort(readdir(joinpath(@__DIR__, "e2e")))
                (endswith(f, ".jl") && f != "common.jl") || continue
                include_isolated(joinpath(@__DIR__, "e2e", f))
            end
            include_isolated(joinpath(@__DIR__, "test_l96_local.jl"))   # research/l96_local (Mosek)
        end
    end
end
