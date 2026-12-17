# Shared setup for e2e tests: the examples/aux drivers on the shared problem data.
@isdefined(AUX_COMMON_LOADED) || include(joinpath(@__DIR__, "..", "..", "examples", "auxfn", "common_aux.jl"))
const E2E_PARAMS = (threads = 4, time_limit = 120.0)
e2e(params) = merge(params, E2E_PARAMS)
