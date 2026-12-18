# Task 3 (review 28 §B4–B5): DD / scaled-DD inner approximations and an exchange (cutting-plane) LP
# on the B1 quadratic KS head problem, compared with the exact head SDP (KSHeadTail.search_quadratic).
#   julia --project=test research/ks_headtail/b1_variants.jl
using LinearAlgebra, Printf
import JuMP, MosekTools
include(joinpath(@__DIR__, "KSHeadTail.jl"))
using .KSHeadTail
const KH = KSHeadTail
const MOI = JuMP.MOI

"Affine data of the head problem, identical to search_quadratic (θ = U, a, w(even ≤ J), t)."
function head_data(; ν = 4 // 49, J, K)
    νf = Float64(ν)
    js = collect(2:2:J)
    nw = length(js)
    p = 2 + 2nw
    n = K + 1
    A0 = zeros(n, n)
    for k in 1:K
        A0[k+1, k+1] = -0.5
    end
    As = Matrix{Float64}[]
    M = zeros(n, n); M[1, 1] = 1; push!(As, M)
    push!(As, Matrix(Diagonal([0.0; [-KH.λ(k, νf) for k in 1:K]])))
    for j in js
        M = zeros(n, n)
        M[1, j+1] = M[j+1, 1] = -KH.λ(j, νf) / 2
        for q in 1:j-1
            M[q+1, j-q+1] += j / 4
        end
        for q in 1:K-j
            M[q+1, q+j+1] -= j / 4
            M[q+j+1, q+1] -= j / 4
        end
        push!(As, M)
    end
    for j in js
        M = zeros(n, n)
        for i in max(1, K - j + 1):K
            M[i+1, i+1] = -j / 4
        end
        push!(As, M)
    end
    # linear rows g0 + Gθ ≥ 0
    rows = Vector{Vector{Float64}}(); g0 = Float64[]
    for t in 1:nw
        r = zeros(p); r[2+t] = -1; r[2+nw+t] = 1; push!(rows, r); push!(g0, 0)
        r = zeros(p); r[2+t] = 1; r[2+nw+t] = 1; push!(rows, r); push!(g0, 0)
    end
    r = zeros(p); r[2] = 1; push!(rows, r); push!(g0, 0)
    r = zeros(p); r[2] = -KH.λ(K + 1, νf)
    for (t, j) in enumerate(js)
        r[2+nw+t] = -j / 2
    end
    push!(rows, r); push!(g0, -0.5)
    G = reduce(vcat, permutedims.(rows))
    pattern = [(i, j) for i in 1:n for j in i+1:n if any(A -> A[i, j] != 0, As) || A0[i, j] != 0]
    return (; A0, As, G, g0, js, nw, p, n, pattern)
end

Hexpr(d, θ) = begin
    H = [JuMP.AffExpr(d.A0[i, j]) for i in 1:d.n, j in 1:d.n]
    for k in 1:d.p, I in findall(!iszero, d.As[k])
        JuMP.add_to_expression!(H[I], d.As[k][I], θ[k])
    end
    H
end
Hval(d, θ) = d.A0 + sum(θ[k] * d.As[k] for k in 1:d.p)

"Extract (a, w::Dict) from θ."
aw(d, θ) = (θ[2], Dict(j => θ[2+t] for (t, j) in enumerate(d.js)))

"Rationalise, compute exact optimal U for that θ, verify uniformly. Returns (Ucert, ok) or (NaN,false)."
function prove(d, θ, K; backoff = (0.0, 1e-9, 1e-7, 1e-5, 1e-3, 1e-2))
    a, w = aw(d, θ)
    for ε in backoff
        o = KH.rationalize_cert(4 // 49, a * (1 + ε), w, K)
        o === nothing && continue
        v = KH.verify_uniform(o[1])
        v.ok && return (Float64(o[1].U), true, ε)
    end
    return (NaN, false, NaN)
end

function model(silent = true)
    m = JuMP.Model(MosekTools.Optimizer)
    silent && JuMP.set_silent(m)
    JuMP.set_attribute(m, "MSK_IPAR_NUM_THREADS", 4)
    m
end

"(a) DD (LP) or scaled DD (2×2 PSD edge blocks, rotated SOC) on the band pattern."
function solve_dd(d; scaled::Bool, full::Bool = false)
    m = model()
    JuMP.@variable(m, θ[1:d.p])
    JuMP.@constraint(m, d.g0 .+ d.G * θ .>= 0)
    H = Hexpr(d, θ)
    n = d.n
    used = [JuMP.AffExpr(0) for _ in 1:n]
    for (i, j) in (full ? [(i, j) for i in 1:n for j in i+1:n] : d.pattern)
        if scaled
            x = JuMP.@variable(m, [1:2])
            # [x1 H_ij; H_ij x2] ⪰ 0  ⇔  (x1, x2/2... ) rotated SOC: 2·(x1/2)·x2 ≥ H_ij²
            JuMP.@constraint(m, [x[1] / 2, x[2], H[i, j]] in JuMP.RotatedSecondOrderCone())
            JuMP.add_to_expression!(used[i], x[1]); JuMP.add_to_expression!(used[j], x[2])
        else
            s = JuMP.@variable(m, lower_bound = 0)
            JuMP.@constraint(m, s >= H[i, j]); JuMP.@constraint(m, s >= -H[i, j])
            JuMP.add_to_expression!(used[i], s); JuMP.add_to_expression!(used[j], s)
        end
    end
    for i in 1:n
        JuMP.@constraint(m, H[i, i] - used[i] >= 0)
    end
    JuMP.@objective(m, Min, θ[1])
    t = @elapsed JuMP.optimize!(m)
    st = JuMP.termination_status(m)
    st in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL) || return (U = NaN, θ = nothing, t = t, st = st)
    return (U = JuMP.value(θ[1]), θ = JuMP.value.(θ), t = t, st = st)
end

"(b) Exchange: LP master with eigenvector cuts vᵀH(θ)v ≥ 0."
function solve_exchange(d; maxrounds = 200, ncut = 8, tol = 1e-9, box = 1e3, log = nothing)
    m = model()
    JuMP.@variable(m, -box <= θ[1:d.p] <= box)
    JuMP.set_upper_bound(θ[1], 1e4)
    JuMP.@constraint(m, d.g0 .+ d.G * θ .>= 0)
    for i in 1:d.n            # initial cuts: diagonal entries ≥ 0 (v = e_i)
        JuMP.@constraint(m, d.A0[i, i] + sum(d.As[k][i, i] * θ[k] for k in 1:d.p) >= 0)
    end
    JuMP.@objective(m, Min, θ[1])
    tlp = 0.0; teig = 0.0; cuts = 0
    θv = zeros(d.p); hist = Float64[]
    rounds = 0
    λmin = -Inf
    for r in 1:maxrounds
        rounds = r
        tlp += @elapsed JuMP.optimize!(m)
        JuMP.termination_status(m) == MOI.OPTIMAL || break
        θv = JuMP.value.(θ)
        push!(hist, θv[1])
        teig += @elapsed begin
            H = Symmetric(Hval(d, θv))
            F = eigen(H)
        end
        λmin = F.values[1]
        scale = maximum(abs, diag(H)[1:min(end, 60)])
        λmin >= -tol * scale && break
        for k in 1:min(ncut, d.n)
            F.values[k] < -tol * scale || break
            v = F.vectors[:, k]
            # vᵀ(A0 + Σθ A_i)v ≥ 0
            coef = [dot(v, d.As[i] * v) for i in 1:d.p]
            JuMP.@constraint(m, dot(v, d.A0 * v) + sum(coef[i] * θ[i] for i in 1:d.p) >= 0)
            cuts += 1
        end
    end
    return (U = θv[1], θ = θv, rounds = rounds, cuts = cuts, tlp = tlp, teig = teig, λmin = λmin, hist = hist)
end

"Proof for an outer (cut) iterate: smallest s ∈ (0,1] (bisection) with (1−s)θ + sθ_in provable."
function prove_toward(d, θ, θin, K)
    p0 = prove(d, θ, K; backoff = (0.0,))
    p0[2] && return (p0[1], 0.0)
    lo, hi = 0.0, 1.0
    best = prove(d, θin, K; backoff = (0.0,))
    best[2] || return (NaN, NaN)
    for _ in 1:30
        mid = (lo + hi) / 2
        pm = prove(d, (1 - mid) * θ + mid * θin, K; backoff = (0.0,))
        if pm[2]
            hi = mid; best = pm
        else
            lo = mid
        end
    end
    return (best[1], hi)
end

out = IOBuffer()
say(s) = (println(s); println(out, s); flush(stdout))
say("# B1 variants: DD, scaled DD, exchange vs the exact head SDP (KS ν = 4/49, V = aE + Σ even w_j b_j)\n")
say("Proven U = exact optimal U for the rationalised (a, w) of each method (rationalize_cert + verify_uniform);")
say("'ε' = relative increase of a needed for the rationalised θ to pass; for exchange, s = weight on a provable\ninterior point (best DD/SDD θ, embedded from J=8 if needed) in the smallest provable convex combination.\n")
say("| J | K | method | method U | proven U | ε | loss vs SDP (proven) | time s | notes |")
say("|---:|---:|---|---:|---:|---:|---:|---:|---|")
exlog = String[]
const INTERIOR = Dict{Int,Any}()
for J in (8, 24), K in (16, 32, 64, 256)
    K >= J || continue
    d = head_data(; J, K)
    s = KH.search_quadratic(; J, K, optimizer = MosekTools.Optimizer)
    ps = prove(d, [s.U; s.a; [s.w[j] for j in d.js]; [abs(s.w[j]) for j in d.js]], K)
    say(@sprintf("| %d | %d | SDP (dual) | %.6f | %.6f | %g | 0 | %.2f | %s |", J, K, s.U, ps[1], ps[3], s.time, s.status))
    Uref = ps[1]
    θin = nothing
    for (nm, sc, fl) in (("DD (LP)", false, false), ("scaled DD band (SOCP)", true, false), ("scaled DD full graph (SOCP)", true, true))
        fl && K > 64 && continue
        r = solve_dd(d; scaled = sc, full = fl)
        if r.θ === nothing
            say(@sprintf("| %d | %d | %s | — | — | — | — | %.2f | %s |", J, K, nm, r.t, r.st))
            continue
        end
        pr = prove(d, r.θ, K)
        pr[2] && (θin === nothing || pr[1] < θin[1]) && (θin = (pr[1], r.θ))
        say(@sprintf("| %d | %d | %s | %.6f | %.6f | %g | %.6f | %.2f | %s |", J, K, nm, r.U, pr[1], pr[3], pr[1] - Uref, r.t, r.st))
    end
    θin === nothing && haskey(INTERIOR, K) && (θin = INTERIOR[K])
    θin !== nothing && J == 8 && (INTERIOR[K] = θin)
    K == 256 && J == 8 && continue
    te = @elapsed r = solve_exchange(d)
    if θin === nothing
        pr = (NaN, NaN)
    else
        θi = θin[2]
        if length(θi) != d.p          # embed a J=8 interior point into the J=24 family (w_j = t_j = 0, j > 8)
            nw8 = (length(θi) - 2) ÷ 2
            θi = [θi[1:2+nw8]; zeros(d.nw - nw8); θi[3+nw8:end]; zeros(d.nw - nw8)]
        end
        pr = prove_toward(d, r.θ, θi, K)
    end
    say(@sprintf("| %d | %d | exchange (LP+eig cuts) | %.6f | %.6f | s=%.3g | %.6f | %.2f | %d rounds, %d cuts, LP %.2f s, eig %.2f s, final λmin %.2e |",
        J, K, r.U, pr[1], pr[2], pr[1] - Uref, te, r.rounds, r.cuts, r.tlp, r.teig, r.λmin))
    h = r.hist
    idx = unique(filter(i -> 1 <= i <= length(h), [1, 2, 5, 10, 20, 50, 100, 150, length(h)]))
    push!(exlog, @sprintf("| %d | %d | %s |", J, K, join([@sprintf("%d: %.4f", i, h[i]) for i in idx], "; ")))
end
say("\n## Exchange master value (a lower estimate for the head problem) by round\n")
say("| J | K | round: master U |")
say("|---:|---:|---|")
foreach(say, exlog)
say(@sprintf("\nPeak RSS %.2f GB", Sys.maxrss() / 2^30))
mkpath(joinpath(@__DIR__, "results"))
write(joinpath(@__DIR__, "results", "b1_variants.md"), String(take!(out)))
