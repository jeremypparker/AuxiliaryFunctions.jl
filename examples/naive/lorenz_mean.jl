# Naive baseline for lorenz_mean (see common_naive.jl). Entry point: run_naive(params) -> row.
include(joinpath(@__DIR__, "common_naive.jl"))
include(joinpath(@__DIR__, "..", "problems", "lorenz_mean.jl"))

function run_naive(params::NamedTuple)
    kw = Base.structdiff(params, NamedTuple{(:time_limit, :threads)})
    P = lorenz_mean(; kw...)
    naive_time_average(P, params)
end
