function driver_path(method, problem)
    root = joinpath(@__DIR__, "..", "examples")
    path = joinpath(root, method, problem * ".jl")
    return method == "aux" && !isfile(path) ? joinpath(root, "auxfn", problem * ".jl") : path
end
