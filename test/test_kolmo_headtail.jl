# Quadratic joint head/tail Kolmogorov certificates (agent_reports/12, research/kolmogorov_headtail).
#
# Coordinate map report 12 (velocity) ↔ examples/problems/kolmogorov.jl (vorticity)
# ---------------------------------------------------------------------------------
# kolmogorov.jl: ω = ∂ₓv − ∂ᵧu = Σ_k a_k e^{ik·x}, half plane k > (0,0) lexicographically
# (k_x ≥ 1, or k_x = 0 and k_y ≥ 1), z = [Re a; Im a], a_{−k} = conj(a_k).  Its forcing a_{(0,4)} = −2
# is the vorticity of f = sin(4y)e_x and its interaction −(p×q)(1/λ_p − 1/λ_q) is ∂ₜω = −u·∇ω with
# u = (ψ_y, −ψ_x), ω = −Δψ.  Report 12 / verify.py: mode k = (i, b) carries u_k = c_k (b, −i)
# (un-normalised transverse vector).  Then ω_k = i(k_x v_k − k_y u_k) = −iλ_k c_k, so
#
#       c_k = i a_k / λ_k,     ‖u_k‖² (with its conjugate) = 2λ_k|c_k|² = 2|a_k|²/λ_k.
#
# A real symmetric chain block Q (verify.py: Q_ll = λD(λ), Q_lm = w_j j i (b_l+b_m)/4) acts as
# 2 Re Σ Q_lm conj(c_l)c_m = 2 Σ Q_lm (re_l re_m + im_l im_m)/(λ_lλ_m): the factor i cancels, no re–im
# coupling.  Shear coordinates: u = Σ α_j sin(jy)e_x ⇔ a_{(0,j)} = −jα_j/2, so
#       ⟨sin(jy)e_x, u⟩ = α_j/2 = −Re a_{(0,j)}/j,   E = ½‖u‖² = Σ z²/λ,   Z = ½‖∇u‖² = Σ z²,
# and Φ = 2νΣz² = ν‖∇u‖² (spatial averages).  Residual (report 12): R = ν‖∇u‖² − L − V̇ = Φ − L − L_f V.
using Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "examples", "problems", "kolmogorov.jl"))
include(joinpath(@__DIR__, "..", "research", "kolmogorov_headtail", "KolmoQuadratic.jl"))
using .KolmoQuadratic
const KQ = KolmoQuadratic
const QQ = Rational{BigInt}

"Exact Lie derivative of V = Σ v_i z_i² + Σ ℓ_i z_i (+ const) along the problem's (c, L, B) dynamics."
function lie_diag(dyn, v::Dict{Int,QQ}, ℓ::Dict{Int,QQ})
    out = Dict{Vector{Int},QQ}()
    add!(m, c) = (out[sort(m)] = get(out, sort(m), QQ(0)) + c)
    g(i) = (get(v, i, QQ(0)), get(ℓ, i, QQ(0)))           # ∂V/∂z_i = 2v_i z_i + ℓ_i
    for i in 1:dyn.n
        vi, li = g(i)
        iszero(dyn.c[i]) && continue
        iszero(vi) || add!([i], 2vi * dyn.c[i]); iszero(li) || add!(Int[], li * dyn.c[i])
    end
    for (i, j, c) in dyn.L
        vi, li = g(i)
        iszero(vi) || add!([i, j], 2vi * c); iszero(li) || add!([j], li * c)
    end
    for (i, j, k, c) in dyn.B
        vi, li = g(i)
        iszero(vi) || add!([i, j, k], 2vi * c); iszero(li) || add!([j, k], li * c)
    end
    filter!(p -> !iszero(p.second), out)
end

"Exact R + 2μW (W = Z − 16E) for V = aE + dZ + eE(x) + tZ(x) + Σ w_j⟨sin(jy)e_x,u⟩ on the N-square."
function exact_residual(P, K, z)
    q(k) = QQ(get(z, k, 0))
    half = P.modes; m = length(half)
    ret(k) = abs(k[1]) <= K && abs(k[2]) <= K
    v = Dict{Int,QQ}(); ℓ = Dict{Int,QQ}()
    for (s, k) in enumerate(half)
        lam = k[1]^2 + k[2]^2
        c = q("a") / lam + q("d") + (ret(k) ? q("e") / lam + q("t") : 0)
        v[s] = v[s+m] = c
    end
    for j in KQ.freqs(K)
        ℓ[findfirst(==((0, j)), half)] = -q("w$j") / j
    end
    R = lie_diag(P.dynamics, v, ℓ)
    for k in keys(R); R[k] = -R[k]; end
    add!(mono, c) = (R[mono] = get(R, mono, QQ(0)) + c)
    add!(Int[], -q("L"))
    for (s, k) in enumerate(half), s2 in (s, s + m)
        lam = k[1]^2 + k[2]^2
        add!([s2, s2], 2 * KQ.ν + 2q("mu") * (1 - QQ(16, lam)))     # Φ + 2μ(Z − 16E)
    end
    filter!(p -> !iszero(p.second), R)
end

polydiff(A, B) = filter!(p -> !iszero(p.second), mergewith(+, A, Dict(k => -c for (k, c) in B)))

# generic rational test parameters (not the optimum)
generic(K; joint = false, et = false) = Dict{String,QQ}(
    "L" => 1 // 7, "a" => 13 // 17, "d" => -3 // 101, ("w$j" => QQ((-1)^j * (2j + 3), 7j + 11) for j in KQ.freqs(K))...,
    (joint ? ("mu" => 5 // 1009, "p" => 1 // 211, "h" => 2 // 97, "r" => 3 // 89) : ())...,
    (et ? ("e" => -2 // 31, "t" => 1 // 233) : ())...)

# report-12 K=12 joint proposal, decimals exactly as in solutions.json
const K12_JOINT = Dict(k => KQ.exact_decimal(v) for (k, v) in (
    "L" => "0.05006009273004373", "a" => "0.05640818222323118", "d" => "3.029438496566023e-13",
    "w4" => "-0.10576792561899702", "w12" => "-6.516803675939664e-05", "mu" => "9.42652788830948e-15",
    "t" => "-1.55609295134765e-08", "p" => "3.3933591828215015e-09", "r" => "5.737744498527698",
    "h" => "0.0006892631438482174", "b4" => "0.10587967978761414", "b12" => "0.00011228227162945009",
    "e" => "1.6209296364657694e-06"))

@testset "Kolmogorov quadratic head/tail (report 12)" begin
    @testset "coordinate map" begin
        P = kolmogorov(; kx = 4, ky = 4)
        half = P.modes; m = length(half); i4 = findfirst(==((0, 4)), half)
        # energy/enstrophy as stated are the problem's conserved quadratics
        @test Dict(k => QQ(c) for (k, c) in P.conserved[2].poly) ==
              Dict([s, s] => QQ(1, half[mod1(s, m)][1]^2 + half[mod1(s, m)][2]^2) for s in 1:2m)
        # the forcing vector is f = sin(4y)e_x: ⟨f, f⟩ = −Re a_(0,4)/4 = 1/2 and Φ = ν‖∇u‖²
        @test -P.dynamics.c[i4] // 4 == 1 // 2
        @test Dict(k => QQ(c) for (k, c) in P.observable) == Dict([s, s] => QQ(1, 15) for s in 1:2m)
        # E, Z are exactly conserved by the quadratic part: L_f(aE + dZ) has only linear + quadratic terms
        R = lie_diag(P.dynamics, Dict(s => QQ(13, 17) / (half[mod1(s, m)][1]^2 + half[mod1(s, m)][2]^2) for s in 1:2m), Dict{Int,QQ}())
        @test all(length(k) <= 2 for k in keys(R))
        # the fast Lie derivative agrees with common.jl's term arithmetic
        z = generic(4; joint = true, et = true)
        v = Dict(s => QQ(1, s + 2) for s in 1:2m); ℓ = Dict(i4 => QQ(-3, 5), 3 => QQ(2, 9))
        V = canon(vcat([[s, s] => c for (s, c) in v], [[s] => c for (s, c) in ℓ]))
        @test Dict(k => QQ(c) for (k, c) in lie(V, P.dynamics)) == lie_diag(P.dynamics, v, ℓ)
    end

    @testset "Galerkin K = N = $K, mode $mode: R ≡ report-12 blocks, every monomial" for K in (4, 6, 12), mode in (:free, :sign)
        P = kolmogorov(; kx = K, ky = K)
        z = generic(K)
        mode == :sign && (z["d"] = 5 // 1001)
        R = exact_residual(P, K, z)
        F = report12_form(K, P.modes, z; slack = false)
        @test R == F
        # at the report's own proposals too (free/sign K=12 not embedded: use the generic one)
    end

    @testset "joint, K = $K inside N = $N: mixed rows exact, tail–tail bounded by C" for (K, N) in ((4, 8), (4, 12), (6, 10), (12, 16))
        P = kolmogorov(; kx = N, ky = N)
        half = P.modes; m = length(half)
        z = generic(K; joint = true)
        R = exact_residual(P, K, z)
        F = report12_form(K, half, z; slack = false, tailtail = true)
        @test R == F                                   # B(l) = νl(1+a+dl) + μ(l−16), all mixed entries
        T = polydiff(R, report12_form(K, half, z; slack = false))   # what the report drops
        ret(s) = (k = half[mod1(s, m)]; abs(k[1]) <= K && abs(k[2]) <= K)
        @test !isempty(T)
        @test all(length(mono) == 2 && !ret(mono[1]) && !ret(mono[2]) && mono[1] != mono[2] for mono in keys(T))
        # Gershgorin in unit coordinates σ = z·√(2/λ): entry M = c√(λλ')/4 with |M| ≤ j|w_j|/4 and
        # ≤ 2 neighbours per j in each row ⇒ row sum ≤ C = ½Σ j|w_j|.
        w = Dict(j => z["w$j"] for j in KQ.freqs(K)); C = sum(j * abs(c) / 2 for (j, c) in w)
        λof(s) = (k = half[mod1(s, m)]; k[1]^2 + k[2]^2)
        rows = Dict{Tuple{Int,Int},Int}()
        okentry = true
        for (mono, c) in T
            s, s2 = mono
            k, k2 = half[mod1(s, m)], half[mod1(s2, m)]
            j = abs(k[2] - k2[2])
            okentry &= k[1] == k2[1] && (s <= m) == (s2 <= m) && haskey(w, j) &&
                       c^2 * λof(s) * λof(s2) <= (j * w[j])^2
            for (a, b) in ((s, s2), (s2, s))
                rows[a,j] = get(rows, (a,j), 0) + 1
            end
        end
        @test okentry
        @test maximum(values(rows)) <= 2
        # with slacks the displayed polynomial minorises: R − form = p‖x‖² + (C+h+r)‖y‖² + T
        S = polydiff(R, report12_form(K, half, z; slack = true))
        for s in 1:2m
            λs = λof(s)
            S[[s, s]] = get(S, [s, s], QQ(0)) - 2 * (ret(s) ? z["p"] : C + z["h"] + z["r"]) / λs
        end
        @test polydiff(S, T) |> isempty
    end

    @testset "e, t ≠ 0 (K=4, N=8): only cubic x·y terms beyond the formula; strain bound" begin
        K, N = 4, 8
        P = kolmogorov(; kx = N, ky = N)
        half = P.modes; m = length(half)
        ret(s) = (k = half[mod1(s, m)]; abs(k[1]) <= K && abs(k[2]) <= K)
        z = generic(K; joint = true, et = true)
        R = exact_residual(P, K, z)
        D = polydiff(R, report12_form(K, half, z; slack = false, tailtail = true))
        @test all(length(mono) == 3 for mono in keys(D))                 # quadratic part exact
        @test !any(all(ret, mono) for mono in keys(D))                    # retained cubic cancels
        @test any(count(ret, mono) == 2 for mono in keys(D)) && any(count(ret, mono) == 1 for mono in keys(D))
        @test !any(count(ret, mono) == 0 for mono in keys(D))
        # numerical strain bound |cubic| ≤ (h*/√120)‖∇x‖(2‖x‖‖y‖ + ‖y‖²), h*² = (e,t)M(e,t)ᵀ
        n_, b_, c_ = KQ.sums(K)
        hstar = sqrt(Float64(n_ * z["e"]^2 + 2b_ * z["e"] * z["t"] + c_ * z["t"]^2))
        λv = [half[mod1(s, m)][1]^2 + half[mod1(s, m)][2]^2 for s in 1:2m]
        terms = [(mono, Float64(c)) for (mono, c) in D]
        worst = 0.0
        for trial in 1:200
            zz = randn(2m) .* (rand() < 0.5 ? 1 ./ λv : ones(2m))
            cub = sum(c * prod(zz[i] for i in mono) for (mono, c) in terms)
            x2 = sum(2zz[s]^2 / λv[s] for s in 1:2m if ret(s)); y2 = sum(2zz[s]^2 / λv[s] for s in 1:2m if !ret(s))
            gx = sqrt(sum(2zz[s]^2 for s in 1:2m if ret(s)))
            worst = max(worst, abs(cub) / (hstar / sqrt(120) * gx * (2sqrt(x2 * y2) + y2)))
        end
        @test worst <= 1
        @info "strain bound: worst sampled ratio $worst"
    end

    @testset "exact replay of report-12 K=12 joint certificate" begin
        v = exact_lower(12, K12_JOINT; mode = :joint)
        @test floor(BigInt, v * big(10)^12) == 50060092730
        I, ratio = upper_joint(12, K12_JOINT)
        @test 0 <= I - v < QQ(4, 10^12) && ratio < 1
        bad = copy(K12_JOINT); bad["L"] += QQ(1, 10^9)
        @test !check_lower(12, bad; mode = :joint)[1]
        @test_throws KQ.CertFailure exact_lower(12, bad; mode = :joint)
        bad = copy(K12_JOINT); bad["w4"] *= QQ(11, 10)
        @test !check_lower(12, bad; mode = :joint)[1]
    end

    sol = joinpath(@__DIR__, "..", "..", "..", "agent_reports", "scripts", "astra_joint_tail", "solutions.json")
    if isfile(sol)
        @testset "replay solutions.json K = 4, 8, 12, 16 (verify.py integers)" begin
            S = load_solutions(sol)
            expect = Dict((4, "free") => 67056171956, (4, "sign") => 50086730333, (4, "joint") => 50057366789,
                          (8, "free") => 53033942921, (8, "sign") => 50060078215, (8, "joint") => 50060087889,
                          (12, "free") => 51318804467, (12, "sign") => 50060090216, (12, "joint") => 50060092730,
                          (16, "free") => 50756157371, (16, "sign") => 50060090198, (16, "joint") => 50060091036)
            for ((K, mode), n) in expect
                @test floor(BigInt, exact_lower(K, S[K][mode]; mode = Symbol(mode)) * big(10)^12) == n
            end
        end
    else
        @info "solutions.json not found at $sol; skipping full replay"
    end

    @testset "MOSEK search → rationalise → exact (K = 12)" begin
        import MosekTools, JuMP
        opt = JuMP.optimizer_with_attributes(MosekTools.Optimizer, "MSK_IPAR_NUM_THREADS" => 4,
            "MSK_DPAR_INTPNT_CO_TOL_REL_GAP" => 1e-14, "MSK_DPAR_INTPNT_CO_TOL_PFEAS" => 1e-14,
            "MSK_DPAR_INTPNT_CO_TOL_DFEAS" => 1e-14)
        r = search_joint(12; mode = :joint, optimizer = opt)
        @test abs(r.z["L"] - 0.05006009273004373) < 1e-9
        z, val, δ = rationalize_verify(12, r.z; mode = :joint)
        @test val >= QQ(50060092730, 10^12)
        @test exact_lower(12, z; mode = :joint) == val
        I, _ = upper_joint(12, z)
        @test 0 <= I - val < QQ(4, 10^12)
    end
end

include(joinpath(@__DIR__, "..", "research", "kolmogorov_headtail", "dual_obstruction.jl"))
include(joinpath(@__DIR__, "..", "research", "kolmogorov_headtail", "KolmoLifted.jl"))
using .KolmoLifted

"Replace each signed coefficient with its exact real and imaginary polynomial."
function realify(p,m; component=real)
    out = Dict{Vector{Int},QQ}()
    for (monomial,c) in p
        terms = [(Int[],complex(c))]
        for i in monomial
            terms = [(sort([indices;j]),a*b) for (indices,a) in terms
                     for (j,b) in ((abs(i),1),(abs(i)+m,sign(i)*im))]
        end
        for (indices,a) in terms
            KF.add!(out,indices,component(a))
        end
    end
    return canon(collect(out))
end

@testset "Kolmogorov lifted quartic" begin
    @testset "exact complex dynamics, lifted residual and localisation identity" begin
        P = kolmogorov(;kx=2,ky=4,degree=4)
        M = FourierBox(2,4)
        m = length(P.modes)
        field = to_terms(P.dynamics).f
        for i in 1:m
            @test M.modes[i] == P.modes[i]
            @test realify(M.field[i],m) == field[i]
            @test realify(M.field[i],m;component=imag) == field[i+m]
        end
        B = balances(M)
        @test realify(B.D,m) == P.observable
        @test realify(B.E,m) == P.conserved[2].poly
        @test realify(B.Z,m) == P.conserved[1].poly
        @test lie(realify(B.E,m),P.dynamics) == realify(B.LE,m)
        @test lie(realify(B.Z,m),P.dynamics) == realify(B.LZ,m)
        W = psub(realify(B.Z,m),pscale(realify(B.E,m),16))
        λ = [sum(abs2,k) for k in [P.modes;P.modes]]
        @test padd(lie(W,P.dynamics),pscale(W,32KQ.ν)) ==
              canon([[i,i] => -2KQ.ν*(λ[i]-16)^2/λ[i] for i in eachindex(λ)])
        i = M.index[(1,0)]
        j = M.index[(0,4)]
        b2 = KF.Poly((-i,i) => QQ(1))
        r = KF.Poly((-j,) => QQ(1,2), (j,) => QQ(1,2))
        P0 = perturbation(default_anchor())
        α, β, γ, η, κ = P0.c, P0.d, P0.g, P0.eta, P0.kappa
        shift = copy(r)
        shift[()] = -P0.R.r
        sensor = KF.Poly(k => η*v for (k,v) in shift)
        KF.add!(sensor,(),QQ(1))
        V = padd(pscale(realify(B.E,m),-κ), pscale(realify(mul(B.E,B.E),m),α),
                 pscale(realify(mul(B.E,B.Z),m),β), pscale(realify(mul(B.Z,B.Z),m),γ),
                 realify(mul(sensor,b2),m))
        lifted_lie = padd(
            pmul(padd(constpoly(-κ),pscale(realify(B.E,m),2α),pscale(realify(B.Z,m),β)),realify(B.LE,m)),
            pmul(padd(pscale(realify(B.E,m),β),pscale(realify(B.Z,m),2γ)),realify(B.LZ,m)),
            realify(mul(sensor,KF.derivative(M,b2)),m),
            pscale(realify(mul(b2,KF.derivative(M,r)),m),η))
        @test lie(V,P.dynamics) == lifted_lie
    end

    @testset "reconstructed quadratic dual at K=12" begin
        r = obstruction(12,K12_JOINT)
        @test r.LE > 0
        @test r.LZ > QQ(33,100)
        @test sign.(r.tests) == [1,1,1,-1]
        @test !iszero(r.extension_gap)
    end

    @testset "reference equations and exterior interaction bound" begin
        A = default_anchor()
        R = KolmoLifted.reference(A)
        M = FourierBox(2,2A.K)
        for b in (complex(QQ(1,2),QQ(1,3)),complex(QQ(-2,3),QQ(1,5)))
            x = Dict(i => begin
                (j,k) = M.modes[i]
                j == 0 ? complex(get(A.r,(0,abs(k)),QQ(0))) :
                    j > 0 ? get(A.slopes,(j,k),QQ(0))*b : get(A.slopes,(-j,-k),QQ(0))*conj(b)
            end for i in keys(M.modes))
            form(p) = sum(c*prod((x[i] for i in m);init=1) for (m,c) in p)
            @test form(M.field[M.index[(1,0)]]) == R.gamma*b
            @test form(M.field[M.index[(0,4)]]) == R.f0+R.f2*abs2(b)
        end
        @test all(KolmoLifted.interaction(p,q)^2 <= KolmoLifted.λ(k)
                  for k in ((1,0),(0,4)), p in values(M.modes)
                  for q in (KolmoLifted.difference(k,p),) if q != (0,0))
    end

    @testset "retained energy and enstrophy strain, every cubic coefficient" begin
        K, N = 4, 5
        P = kolmogorov(;kx=N,ky=N)
        M = FourierBox(N,N)
        z = generic(K;joint=true,et=true)
        expected = polydiff(exact_residual(P,K,z),
                            report12_form(K,P.modes,z;slack=false,tailtail=true))
        # u_p=i*a_p*(p_y,-p_x)/|p|². Expand -∫u·(u·∇)g, with
        # g=(e+t*(-Δ))*P_K u, using ordered pairs of velocity modes.
        strain = KF.Poly()
        for (k,(u,v)) in M.modes
            max(abs(u),abs(v)) <= K || continue
            for (i,(x,y)) in M.modes
                p,q = -u-x,-v-y
                j = get(M.index,(p,q),0)
                j != 0 || continue
                c = (x*v-y*u)*(p*u+q*v)*(z["e"]+z["t"]*M.λ[k])/
                    (M.λ[i]*M.λ[j]*M.λ[k])
                KF.add!(strain,KF.mono((i,j,k)),c)
            end
        end
        @test Dict(realify(strain,length(P.modes))) == expected
    end

    @testset "uniform rational certificate replay" begin
        rows = certificates()
        @test all(c.result.ok for c in values(rows))
        @test rows[:cubic].bound == QQ(5013977,100000000)
        @test rows[:quartic].bound == QQ(50139709,1000000000)
        @test rows[:cubic].bound > rows[:quartic].bound > rows[:quadratic].bound > QQ(50060092730,10^12)
        A = default_anchor()
        row = rows[:quartic]
        @test !verify(A,row.parameters;eps=row.eps,bound=row.bound+QQ(1,10000),cells=64).ok
    end
end
