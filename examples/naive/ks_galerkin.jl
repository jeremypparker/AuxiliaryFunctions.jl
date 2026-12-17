# Naive baseline for ks_galerkin (see common_naive.jl). Entry point: run_naive(params) -> row.
include(joinpath(@__DIR__, "common_naive.jl"))
include(joinpath(@__DIR__, "..", "problems", "ks_galerkin.jl"))

function run_naive(params::NamedTuple)
    kw = Base.structdiff(params, NamedTuple{(:time_limit, :threads)})
    P = ks_galerkin(; kw...)
    naive_time_average(P, params)
end
