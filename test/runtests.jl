using Test

"Include a test file in its own module (examples/problems/common.jl defines names like `lie`)."
function include_isolated(path)
    m = Module(Symbol(basename(path)))
    Core.eval(m, :(include(p) = Base.include($m, p)))
    Core.eval(m, :(using Test))
    Base.include(m, path)
end

# AUX_NO_MOSEK=1 runs only the files that need no MOSEK licence (CI without a licence secret).
const NO_MOSEK = get(ENV, "AUX_NO_MOSEK", "0") == "1"
const MOSEK_FREE = ("test_core.jl", "test_dynamics.jl", "test_model.jl", "test_lowering.jl", "test_wedderburn.jl",
                    "test_linear_symmetry.jl", "test_top_kernel.jl")

@testset "AuxiliaryFunctions" begin
    for f in ("test_core.jl", "test_dynamics.jl", "test_model.jl", "test_lowering.jl", "test_symmetry_blocks.jl",
              "test_linear_symmetry.jl", "test_fibres.jl", "test_period.jl", "test_wedderburn.jl", "test_orbit_build.jl", "test_integration.jl", "test_soundness.jl",
              "test_ks_headtail.jl", "test_ks_quartic_headtail.jl", "test_kolmo_headtail.jl",
              "test_shifted.jl", "test_trace_threshold.jl", "test_term_sparsity.jl",
              "test_top_kernel.jl", "test_top_kernel_solve.jl")
        (NO_MOSEK && !(f in MOSEK_FREE)) && continue
        include_isolated(joinpath(@__DIR__, f))
    end
    if get(ENV, "AUX_SKIP_E2E", "0") != "1" && !NO_MOSEK
        @testset "e2e" begin
            for f in sort(readdir(joinpath(@__DIR__, "e2e")))
                (endswith(f, ".jl") && f != "common.jl") || continue
                include_isolated(joinpath(@__DIR__, "e2e", f))
            end
            include_isolated(joinpath(@__DIR__, "test_l96_local.jl"))   # research/l96_local (Mosek)
        end
    end
end
