# Inspect the full quartic SDP's V for mean (x_i − x_{i−1})² (cyclic) at given n: which structures carry it?
include(joinpath(@__DIR__, "full_sdp.jl"))
n = parse(Int, get(ARGS, 1, "16"))
P = lorenz96(; n, degree = 4, observable = :diffsq)
m = aux_model((threads = 4,))
x = state!(m, aux_dynamics(P)); declare_symmetries!(m, P)
V = auxfunction!(m, :V, Poly(x; deg = 1:4))
@variable(m, B)
condition!(m, B - to_known(P.observable) - Lie(V) >= 0; name = "ta")
@objective(m, Min, B)
compile!(m); optimize!(m)
println("bound = ", value(B), "  ", termination_status(m))
cf = coefficients(value(V))
get0(m) = get(cf, m, 0.0)
# quartic: compare with E² = (Σx²)²/4 → x_1^4: 1/4, x_1²x_k²: 1/2
println("x1^4 = ", get0([1,1,1,1]))
for k in 2:n÷2+1; print("x1²x$(k)²=", round(get0(sort([1,1,k,k])), sigdigits=5), "  "); end; println()
nq = count(p -> length(p.first) == 4 && abs(p.second) > 1e-7, cf)
println("nonzero quartic monomials: ", nq)
for (mm, c) in sort(collect(cf); by = p -> -abs(p.second))[1:min(end, 30)]
    length(mm) >= 3 && println(mm, " => ", round(c, sigdigits = 6))
end
# cubic: x1 * x_k * x_l with distances
println("cubic x1³ = ", get0([1,1,1]))
for k in 2:n; print("x1²x$k=", round(get0(sort([1,1,k])), sigdigits=4), " "); end; println()
println("quadratic: ", [round(get0(sort([1,k])), sigdigits=5) for k in 1:n])
println("linear: ", round(get0([1]), sigdigits=6))
