include("KolmoQuadratic.jl")
include("KolmoLifted.jl")
using .KolmoLifted, Printf

# Warm up before timing rational assembly and verification.
certificates()
elapsed = @elapsed rows = certificates()
for kind in (:quadratic,:cubic,:quartic)
    row = rows[kind]
    @assert row.result.ok
    @printf "%-9s L = %.12f (%s), Bernstein margin %.4g\n" kind Float64(row.bound) row.bound Float64(row.result.margin)
end
@printf "Three exact replays including the shared anchor: %.3f s\n" elapsed
