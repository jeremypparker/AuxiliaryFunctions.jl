# barrier_time via AuxiliaryFunctions (native lowering). Entry point: run_aux(params) -> row.
@isdefined(AUX_COMMON_LOADED) || include(joinpath(@__DIR__, "common_aux.jl"))
include(joinpath(@__DIR__, "..", "problems", "barrier_time.jl"))

function run_aux(params::NamedTuple)
    P = barrier_time(; problem_kwargs(params)...)
    row, _ = aux_barrier(P, params)
    return row
end
