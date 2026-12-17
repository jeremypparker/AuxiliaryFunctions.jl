# Naive baseline for lorenz96 (see common_naive.jl). Entry point: run_naive(params) -> row.
include(joinpath(@__DIR__, "common_naive.jl"))
include(joinpath(@__DIR__, "..", "problems", "lorenz96.jl"))

function run_naive(params::NamedTuple)
    kw = Base.structdiff(params, NamedTuple{(:time_limit, :threads)})
    P = lorenz96(; kw...)
    naive_time_average(P, params)
end
