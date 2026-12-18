"Directory under examples/ for a method (`aux` is an alias of `auxfn`)."
method_dir(method) = method == "aux" ? "auxfn" : method

function driver_path(method, problem)
    root = joinpath(@__DIR__, "..", "examples")
    return joinpath(root, method_dir(method), problem * ".jl")
end
