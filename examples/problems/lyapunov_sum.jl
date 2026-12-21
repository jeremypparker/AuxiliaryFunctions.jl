# P6: upper bounds on sums of the leading k Lyapunov exponents via the sphere projection
# of Parker & Goluskin, arXiv:2510.14870 (Prop. 2.6). Duffing mirrors
# C:/Users/jparker002/projects/LEs etc/Parker_Goluskin_LEs/duffing_spherical_projection.jl.
include(joinpath(@__DIR__, "common.jl"))

# additive compound A^[k] of a polynomial matrix A (entries are Polys), lexicographic k-subsets
function _ksubsets(n, k)
    k == 0 && return [Int[]]
    out = Vector{Int}[]
    for s in _ksubsets(n, k - 1), j in (isempty(s) ? 1 : s[end] + 1):n
        push!(out, [s; j])
    end
    out
end
function additive_compound(A, k)
    n = length(A)
    S = _ksubsets(n, k); m = length(S)
    C = [Pair{Vector{Int},Any}[] for _ in 1:m, _ in 1:m]
    for a in 1:m, b in 1:m
        I, J = S[a], S[b]
        if I == J
            C[a, b] = padd([A[i][i] for i in I]...)
        else
            common = intersect(I, J)
            length(common) == k - 1 || continue
            i = only(setdiff(I, J)); j = only(setdiff(J, I))
            # A^[k] e_J = Σ_r e_{j_1}∧…∧A e_{j_r}∧…; replacing j by i in J and re-sorting gives sign (−1)^{pos_I(i)+pos_J(j)}
            s = (-1)^(findfirst(==(i), I) + findfirst(==(j), J))
            C[a, b] = pscale(A[i][j], s)
        end
    end
    C, S
end

"""
    lyapunov_sum(; system = :duffing, k = 1, degx = 4, degz = 2)

Augmented system in (x, z), z ∈ S^{m−1}, m = C(n,k): ẋ = f(x), ż = A z − Φ z with
A = Df^[k] (additive compound) and Φ = zᵀAz. Upper bound B on the mean of Φ
(sum of the top k LEs) via B − Φ − f·∇V ≥ 0 on Ω.

`:duffing` — forced Duffing in 4 variables (α=1, β=−1, γ=3/10, δ=1/5, ω=1), Ω = {x₃²+x₄²=1, |z|²=1}.
  Ansatz exactly as the repo (`duffing_sphere_basis`).
`:lorenz` — Lorenz(10, 28, 8/3), Ω = {x²+y²+(z−38)² ≤ 1600 (trapping ball), |z|²=1}; V = Σ x-monomials
  of degree ≤ degx × even z-monomials of degree ≤ degz, restricted to Lorenz-symmetry-invariant ones.
"""
function lyapunov_sum(; system = :duffing, k = 1, degx = 4, degz = 2)
    if system == :duffing
        α, β, γ, δ, ω = 1, -1, 3 // 10, 1 // 5, 1
        f = [canon([[2] => 1]),
             canon([[2] => -δ, [1] => -β, [1, 1, 1] => -α, [4] => γ]),
             canon([[4] => ω]),
             canon([[3] => -ω])]
        nx = 4
    elseif system == :lorenz
        σ, ρ, β = 10, 28, 8 // 3
        f = [canon([[2] => σ, [1] => -σ]),
             canon([[1] => ρ, [2] => -1, [1, 3] => -1]),
             canon([[1, 2] => 1, [3] => -β])]
        nx = 3
    else
        error("system")
    end
    1 <= k <= nx || throw(ArgumentError("k must be in 1:$nx"))
    Df = [[pderiv(f[i], j) for j in 1:nx] for i in 1:nx]
    A, S = additive_compound(Df, k)
    m = length(S)
    zi = collect(nx+1:nx+m)
    Az = [padd([pmul(A[a, b], pvar(zi[b])) for b in 1:m]...) for a in 1:m]
    Φ = padd([pmul(pvar(zi[a]), Az[a]) for a in 1:m]...)
    F = vcat(f, [psub(Az[a], pmul(Φ, pvar(zi[a]))) for a in 1:m])
    dyn = (form = :terms, n = nx + m, f = F)
    sphere = canon([Int[] => 1, [[z, z] => -1 for z in zi]...])
    xs = collect(1:nx)
    ref = Any[]
    if system == :duffing
        circle = canon([[3, 3] => 1, [4, 4] => 1, Int[] => -1])
        Ω = (ineq = [], eq = [circle, sphere])
        basis(dx, dz) = [vcat(mx, mz) for mx in monomial_list(xs, 0:2:dx) for mz in monomial_list(zi, 0:2:dz)
                         if length(mx) + length(mz) <= max(dx, dz)]
        ansatz = (V = basis(degx, degz),
                  multipliers = [(constraint = circle, monomials = basis(degx, degz + 2)),
                                 (constraint = sphere, monomials = basis(degx + 2, degz))],
                  sparsity = :sign_symmetry,
                  residual = "B − Φ − f·∇V − ρ₁·(x₃²+x₄²−1) − ρ₂·(1−|z|²) is SOS (repo writes +LV: V ↦ −V)")
        syms = [(name = "Duffing inversion x → −x", perm = collect(1:nx+m), sign = [fill(-1, nx); fill(1, m)]),
                (name = "projective z → −z", perm = collect(1:nx+m), sign = [fill(1, nx); fill(-1, m)])]
        hist = Dict((1, 2, 0) => 27.362462945746778, (1, 2, 2) => 14.829513731399508, (1, 2, 4) => 7.1408671398250965,
                    (2, 2, 0) => 31.82307334668497, (2, 2, 2) => 15.589376052361793, (2, 2, 4) => 7.8672161726224425,
                    (3, 2, 0) => 29.78228393011514, (3, 2, 2) => 13.936581440009416, (3, 2, 4) => 7.730485960684453,
                    (1, 4, 0) => 1.366580895598553, (1, 4, 2) => 0.887897346464208, (1, 4, 4) => 0.8878973564196163,
                    (2, 4, 0) => 1.3667561330233238, (2, 4, 2) => 0.8879622813861767, (2, 4, 4) => 0.887897699704169,
                    (3, 4, 0) => 1.3666197566794043, (3, 4, 2) => 0.8878973229927041, (3, 4, 4) => 0.8878972685503255,
                    (1, 6, 0) => 1.1842798911298813, (1, 6, 2) => 0.8878972155315057,
                    (2, 6, 0) => 1.1842664026055596, (2, 6, 2) => 0.8879622681178913,
                    (3, 6, 0) => 1.184801201341233, (3, 6, 2) => 0.8878973025742678)
        haskey(hist, (k, degx, degz)) && push!(ref, (value = hist[(k, degx, degz)], kind = :bound,
            source = "Parker_Goluskin_LEs/duffing_spherical_projection.jl historical MOSEK objective"))
        if k < nx
            push!(ref, (value = 0.8878973801786, kind = :attained,
                source = "Report 14 validates the lower endpoint for the Duffing orbit with two neutral multipliers in Parker & Goluskin, arXiv:2510.14870 §3.1"))
        else
            push!(ref, (value = -δ, kind = :sharp, source = "The sum of all four LEs equals the constant divergence −δ"))
        end
        notes = "Forced Duffing as autonomous 4D system with (x₃,x₄) on the unit circle. Repo uses SignSymmetry sparsity " *
                "and the parity-reduced bases in `ansatz`; the naive baseline mirrors that."
    else
        ball = canon([Int[] => 1600 - 38^2, [3] => 76, [1, 1] => -1, [2, 2] => -1, [3, 3] => -1])
        Ω = (ineq = [ball], eq = [sphere])
        parity(mono) = iseven(count(i -> i in (1, 2) || (k == 1 && i in (zi[1], zi[2])), mono))
        Vb = [vcat(mx, mz) for mx in monomial_list(xs, 0:degx) for mz in monomial_list(zi, 0:2:degz)]
        k == 1 && filter!(parity, Vb)
        ansatz = (V = Vb, sparsity = :none)
        sl = k == 1 ? [-1, -1, 1, -1, -1, 1] : [-1, -1, 1, ones(Int, m)...]
        syms = [(name = "Lorenz (x,y,z)→(−x,−y,z) with its tangent action", perm = collect(1:nx+m), sign = sl),
                (name = "projective z → −z", perm = collect(1:nx+m), sign = [fill(1, nx); fill(-1, m)])]
        λ0 = (-11 + sqrt(1201)) / 2
        if k == 1
            push!(ref, (value = λ0, kind = :sharp,
                source = "The unstable eigenvalue of Df(0) attains the global upper bound in Oeri & Goluskin, arXiv:2212.07565 §3.1"))
            push!(ref, (value = 0.9056, kind = :estimate, source = "Leading LE on the chaotic attractor (numerical)"))
        elseif k == 2
            push!(ref, (value = λ0 - β, kind = :attained,
                source = "Sum of the two largest eigenvalues of Df(0), (−11+√1201)/2 and −8/3 (Oeri thesis §11.2)"))
        else
            push!(ref, (value = -σ - 1 - β, kind = :sharp, source = "The sum of all three LEs equals the constant divergence −σ−1−β"))
        end
        notes = "Lorenz is not in the repo or the paper; formulation follows Prop. 2.6 with a trapping ball: " *
                "W = x²+y²+(z−38)² has LW < 0 outside an ellipsoid on which max W ≈ 1540.3 < 1600, so Ω is forward invariant."
    end
    make_problem(; name = "lyapunov_sum", kind = :lyapunov, params = (; system, k, degx, degz),
        n = nx + m, varnames = [["x$i" for i in 1:nx]; ["z$(join(s))" for s in S]],
        dynamics = dyn, observable = Φ, direction = :upper, sets = (Ω = Ω,),
        degree = degx + degz, ansatz, symmetries = syms, reference = ref, notes,
        conserved = [], fibre = (k = k, x_idx = xs, z_idx = zi))
end
