# Power-of-two variable scaling (report 19, pass 7).
#
# Substituting x = S·y with S = diag(2^u) turns "p(x) ≥ 0 on {g ≥ 0}" into the
# equivalent "p(Sy) ≥ 0 on {g(Sy) ≥ 0}". In the IR this only multiplies row α
# of every A by s^α = 2^{α·u} and rescales the localisers: exact in any
# coefficient ring, decisions unchanged, Gram bases unchanged (monomial bases
# in y). It strongly affects conditioning: Lorenz with degree ≥ 4 V is
# SLOW_PROGRESS unscaled and OPTIMAL (bound 27) with automatic scales.
#
# After this pass, A_c = D_s · C_c · H with D_s = diag(s^α); the scales are in
# ir.options[:scales] (log2, per variable). The reduced decisions are then
# rescaled by powers of two (H ← H·diag(2^w)) so that every column's largest
# coefficient is ≈ 1, which is what substituting x = Sy into V's coefficients
# would do for monomial ansätze.
#
# `:auto` scales: a short adaptive RK4 simulation of the declared dynamics from
# a small random state estimates the RMS size of each state variable on the
# attractor (max |x_i| over the second half); log2 scales are its rounded logarithms (averaged over orbits of the
# declared symmetries, clamped to [minlog2, maxlog2] and to at most `spread` below the largest). This is a conditioning heuristic only: any
# scales give an exactly equivalent problem. If the simulation blows up or
# would be too expensive, no scaling is applied.

"Scale variables and balance decision columns by powers of two. Set `scales` to `:auto`, `:gram`, a vector of log₂ scales, or `nothing` for column balancing alone."
Base.@kwdef struct Scaling <: AbstractPass
    scales::Any = :auto          # :auto, a vector of log2 scales per variable, or nothing
    minlog2::Int = -4
    maxlog2::Int = 8
    spread::Int = 0              # no state scale more than 2^spread below the largest (0: uniform)
    maxwork::Float64 = 3e8       # flop budget for the simulation
    minlog2_gram::Int = -24      # lower clamp for `:gram` scales (see gram_scaling.jl)
end

"Float64 right-hand side closure for a dynamics object."
function _rhs64(d::QuadraticDynamics)
    c = Float64.(d.c)
    L = [(Int32[j for (j, _) in r], Float64[v for (_, v) in r]) for r in d.L]
    Bt = [(Int32[j for (j, _, _) in r], Int32[k for (_, k, _) in r], Float64[v for (_, _, v) in r]) for r in d.B]
    work = sum(length(r[1]) for r in L; init = 0) + 2 * sum(length(r[1]) for r in Bt; init = 0) + d.n
    f! = function (dx, x)
        @inbounds for i in eachindex(dx)
            s = c[i]
            lj, lv = L[i]
            for q in eachindex(lj)
                s += lv[q] * x[lj[q]]
            end
            bj, bk, bv = Bt[i]
            for q in eachindex(bj)
                s += bv[q] * x[bj[q]] * x[bk[q]]
            end
            dx[i] = s
        end
        dx
    end
    return f!, work
end
function _rhs64(d::PolyDynamics)
    rows = [[(indices(repack(PackedMono{16}, m)), Float64(c)) for (m, c) in fi.terms] for fi in d.f]
    work = sum(sum(length(t[1]) + 1 for t in r; init = 0) for r in rows; init = 0)
    f! = function (dx, x)
        for i in eachindex(dx)
            s = 0.0
            for (idx, c) in rows[i]
                t = c
                for v in idx
                    t *= x[v]
                end
                s += t
            end
            dx[i] = s
        end
        dx
    end
    return f!, work
end

"Max |x_i| over the second half of an adaptive RK4 run (or nothing)."
function simulate_rms(dyn; maxwork = 3e8, seed = 7, maxsteps = 40_000)
    f!, work = _rhs64(dyn)
    n = nstates(dyn)
    steps = min(maxsteps, floor(Int, maxwork / max(4work, 1)))
    steps < 2000 && return nothing
    rng = MersenneTwister(seed)
    x = 0.1 .* randn(rng, n) .+ 0.01
    k1 = similar(x); k2 = similar(x); k3 = similar(x); k4 = similar(x); y = similar(x)
    dt = 1e-3
    acc = zeros(n); cnt = 0
    for s in 1:steps
        f!(k1, x)
        scale = 1 + maximum(abs, x)
        while dt * maximum(abs, k1) > 0.05 * scale && dt > 1e-9
            dt /= 2
        end
        @. y = x + dt / 2 * k1; f!(k2, y)
        @. y = x + dt / 2 * k2; f!(k3, y)
        @. y = x + dt * k3;     f!(k4, y)
        @. x = x + dt / 6 * (k1 + 2k2 + 2k3 + k4)
        all(isfinite, x) || return nothing
        maximum(abs, x) > 1e8 && return nothing
        dt * maximum(abs, k1) < 0.005 * scale && (dt = min(2dt, 0.05))
        if s > steps ÷ 2
            acc .= max.(acc, abs.(x)); cnt += 1
        end
    end
    return acc
end

function _auto_scales(ir::ProblemIR, p::Scaling)
    u = zeros(Int, ir.nvars)
    # the time variable: scale its interval into [-1, 1] (monomials tᵏ stay O(1); the
    # time-dependent barrier at degree ≥ 16 stalls otherwise)
    iv = get(ir.options, :interval, nothing)
    if ir.tvar > 0 && iv !== nothing
        tm = max(abs(Float64(iv[1])), abs(Float64(iv[2])))
        tm > 0 && (u[ir.tvar] = clamp(ceil(Int, log2(tm) - 1e-9), p.minlog2, p.maxlog2))
    end
    dyn = get(ir.options, :dynamics, nothing)
    dyn === nothing && return u
    rms = simulate_rms(dyn; maxwork = p.maxwork)
    rms === nothing && return u
    lr = log2.(max.(rms, 2.0^(p.minlog2 - 1)))
    # average over orbits of the declared symmetries (variables permuted together)
    n = length(lr)
    parent = collect(1:n)
    findr(i) = parent[i] == i ? i : (parent[i] = findr(parent[i]))
    for g in ir.symmetries, i in 1:min(n, length(g.perm))
        g.perm[i] <= n || continue
        a, b = findr(i), findr(g.perm[i])
        a == b || (parent[a] = b)
    end
    groups = Dict{Int,Vector{Int}}()
    for i in 1:n
        push!(get!(() -> Int[], groups, findr(i)), i)
    end
    for (_, idx) in groups
        v = sum(lr[idx]) / length(idx)
        u[idx] .= clamp(round(Int, v), p.minlog2, p.maxlog2)
    end
    # strongly damped variables (tiny on the attractor) would otherwise get tiny
    # scales that wreck conditioning of energy-like certificates (KS N = 64 is
    # SLOW_PROGRESS with spread ≥ 1, OPTIMAL uniform; Lorenz is fine uniform)
    top = maximum(u[1:n])
    u[1:n] .= max.(u[1:n], top - p.spread)
    return u
end

function _scale_poly(p::SPoly{T,B}, u::Vector{Int}) where {T,B}
    out = SPoly{T,B}()
    for (m, c) in p.terms
        k = sum(e * u[i] for (i, e) in exponents(m); init = 0)
        addto!(out.terms, m, c * _pow2(T, k))
    end
    return out
end
_pow2(::Type{T}, k::Int) where {T} = k >= 0 ? convert(T, big(2)^k) : inv(convert(T, big(2)^(-k)))

"Rescale every reduced decision by a power of two so its largest coefficient is ≈ 1 (exact reparametrisation)."
function _balance_columns!(ir::ProblemIR{T}) where {T}
    nz1 = size(ir.H, 2)
    mx = zeros(nz1)
    for c in ir.conditions, A in (c.A, param_matrix(c))
        A === nothing && continue
        for j in 2:nz1, k in nzrange(A, j)
            mx[j] = max(mx[j], abs(Float64(nonzeros(A)[k])))
        end
    end
    w = [j == 1 || mx[j] == 0 ? 0 : -round(Int, log2(mx[j])) for j in 1:nz1]
    all(iszero, w) && return
    K = sparse(1:nz1, 1:nz1, [_pow2(T, k) for k in w], nz1, nz1)
    reparametrize!(ir, K)
    return
end

function run_pass!(p::Scaling, ir::ProblemIR{T,B}) where {T,B}
    @_timed_pass ir passname(p) begin
        if p.scales === nothing
            ("off", (;))
        else
            u = p.scales === :auto ? _auto_scales(ir, p) : p.scales === :gram ? _gram_scales(ir, p) : collect(Int, p.scales)
            length(u) == ir.nvars || throw(ArgumentError("Scaling: need $(ir.nvars) log2 scales"))
            if all(iszero, u)
                ir.options[:scales] = u
                ("all scales 1", (; scales = u))
            else
                for c in ir.conditions
                    d = [_pow2(T, sum(e * u[i] for (i, e) in exponents(m); init = 0)) for m in c.monos]
                    c.A = sparse(Diagonal(d)) * c.A
                    haskey(c.info, :param_A) && (c.info[:param_A] = sparse(Diagonal(d)) * c.info[:param_A])
                    c.localisers = [_scale_poly(g, u) for g in c.localisers]
                    c.equalities = [_scale_poly(h, u) for h in c.equalities]
                    c.info[:scaled] = true
                end
                ir.options[:scales] = u
                _balance_columns!(ir)
                ("log2 scales " * join(["$(ir.varnames[i])=$(u[i])" for i in 1:min(ir.nvars, 8)], ", ") *
                 (ir.nvars > 8 ? ", …" : ""), (; scales = u))
            end
        end
    end
end
