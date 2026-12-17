using Test

@testset "AuxiliaryFunctions" begin
    include("test_core.jl")
    include("test_dynamics.jl")
    include("test_model.jl")
    include("test_lowering.jl")
    if get(ENV, "AUX_SKIP_E2E", "0") != "1"
        @testset "e2e" begin
            for f in sort(readdir(joinpath(@__DIR__, "e2e")))
                endswith(f, ".jl") && include(joinpath(@__DIR__, "e2e", f))
            end
        end
    end
end
