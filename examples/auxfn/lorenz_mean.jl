# lorenz_mean via AuxiliaryFunctions (native lowering). Entry point: run_aux(params) -> row.
@isdefined(AUX_COMMON_LOADED) || include(joinpath(@__DIR__, "common_aux.jl"))
include(joinpath(@__DIR__, "..", "problems", "lorenz_mean.jl"))

function run_aux(params::NamedTuple)
    P = lorenz_mean(; problem_kwargs(params)...)
    row, _ = aux_time_average(P, params)
    return row
end
