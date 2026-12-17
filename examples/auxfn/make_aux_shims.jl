# examples/aux/<problem>.jl must exist for the bench harness (bench/worker.jl), but
# "aux" is a reserved device name on Windows, so git cannot track files under it.
# The drivers live here in examples/auxfn/; this script (re)creates the one-line
# shims in examples/aux/. Run: julia examples/auxfn/make_aux_shims.jl
dir = joinpath(@__DIR__, "..", "aux")
mkpath(dir)
for f in readdir(@__DIR__)
    (endswith(f, ".jl") && f != "make_aux_shims.jl" && f != "common_aux.jl") || continue
    write(joinpath(dir, f), "# shim: the driver lives in examples/auxfn (see make_aux_shims.jl)\ninclude(joinpath(@__DIR__, \"..\", \"auxfn\", \"$f\"))\n")
end
println("shims written to ", dir)
