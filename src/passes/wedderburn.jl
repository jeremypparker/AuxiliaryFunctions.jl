# Wedderburn (isotypic) decomposition of a Gram basis under a finite group of
# signed permutations (general, non-abelian case; cf. symmetry_blocks.jl).
#
# G acts on span(basis) by signed permutation matrices P_g. A G-invariant real
# symmetric PSD Gram matrix Q is parametrised exactly (no loss) by one small
# PSD block H_b per isotypic class:
#
#     Q = Σ_b Σ_{i=1}^{d_b} f_b · Re(U_{b,i} H_b U_{b,i}ᴴ),   f_b = hermitian ? 2 : 1,
#
# where U_{b,i} (|basis| × m_b) holds component i of the m_b aligned copies of a
# complex irrep ρ_b (P_g U_{b,i} = Σ_j U_{b,j} ρ_b(g)_{ji}, the same ρ_b for all copies).
#
#   * real type (ρ ≅ ρ̄ with a real form): real U, real symmetric H, f = 1;
#   * complex type (ρ ≇ ρ̄): copies of ρ only, Hermitian H, f = 2 (stands for ρ̄ too);
#   * quaternionic type: all 2m complex copies of ρ inside the m real copies,
#     Hermitian H of size 2m, f = 2 (complete; the parametrisation is redundant,
#     Σ f·m·d over such blocks is twice their real dimension).
#
# Algorithm (all work is per monomial orbit, or per orbit × reference orbit):
#   1. Enumerate G; conjugacy classes by BFS under conjugation by the generators;
#      a random real class function c gives the central element Z = Σ_g c(g) P_g,
#      which acts on a complex irrep ρ by a scalar ω_ρ (ω_ρ̄ = conj ω_ρ). ω is
#      the isomorphism-class key.
#   2. Per orbit O (signed-transitive): a generic commutant element
#      A = Reynolds(e_1 vᵀ) (cost |O|·|G|); the eigenspaces of A + Aᵀ are the
#      real-irreducible subrepresentations W. Restricting A and Z to W gives the
#      type: antisymmetric part of WᵀZW ≠ 0 ⇒ complex; else antisymmetric part
#      of WᵀAW ≠ 0 ⇒ quaternionic; else real. Complex/quaternionic W are split
#      into complex irreducibles by the Hermitian matrix i·(antisymmetric part).
#   3. Copies of one class are aligned to a reference copy V_ref (in orbit R)
#      through a generic intertwiner B = Reynolds(e_a vᵀ): span(O) → span(R):
#      T = V_refᴴ B V = c·unitary (Schur), V ← V Tᴴ/|c|.
# Every random choice is validated (invariance, irreducibility, Schur form);
# failures retry with fresh randomness and finally throw — never a lossy result.

using Random: AbstractRNG, MersenneTwister

struct IsoBlock{M<:AbstractMatrix{ComplexF64}}
    U::M  # |basis| × (m*d); column (i-1)*m + c = component i of copy c
    m::Int                 # multiplicity = size of the shared Gram block H
    d::Int                 # dimension of the complex irrep
    hermitian::Bool        # false: U real, H real symmetric; true: H Hermitian, contributes 2·Re
end

function Base.show(io::IO, b::IsoBlock)
    print(io, "IsoBlock(", size(b.U, 1), "×", size(b.U, 2), ", m = ", b.m, ", d = ", b.d,
        b.hermitian ? ", hermitian" : ", real", ")")
end

_inv_ps(p::Vector{Int}, s::Vector{Int8}) = (q = invperm(p); t = similar(s); t[p] .= s; (q, t))

"Random real class function c(g) = r_C/|C| on the enumerated group (classes by BFS)."
function _wd_class_function(G::SymGroup, ps, ss, rng::AbstractRNG)
    nG = length(ps)
    index = Dict{Tuple{Vector{Int},Vector{Int8}},Int}()
    for e in 1:nG
        index[(ps[e], ss[e])] = e
    end
    length(index) == nG || error("isotypic_blocks: duplicate group elements")
    gens = [_pad(g, G.nvars) for g in G.gens]
    invs = [_inv_ps(p, s) for (p, s) in gens]
    cls = zeros(Int, nG)
    sizes = Int[]
    for e in 1:nG
        cls[e] == 0 || continue
        push!(sizes, 1)
        nc = length(sizes)
        cls[e] = nc
        stack = [e]
        while !isempty(stack)
            x = pop!(stack)
            for (h, hi) in zip(gens, invs)
                tp, ts = _compose(ps[x], ss[x], hi[1], hi[2])
                yp, ys = _compose(h[1], h[2], tp, ts)
                y = get(index, (yp, ys), 0)
                y == 0 && error("isotypic_blocks: group enumeration not closed under conjugation")
                if cls[y] == 0
                    cls[y] = nc
                    sizes[nc] += 1
                    push!(stack, y)
                end
            end
        end
    end
    r = randn(rng, length(sizes))
    return [r[cls[e]] / sizes[cls[e]] for e in 1:nG]
end

# signed local images of the orbit's monomials under every element (k × |G|)
function _wd_images(ps, ss, orbit::Vector{PackedMono{B}}, w::GroupWork) where {B}
    k = length(orbit); nG = length(ps)
    pos = Dict(m => i for (i, m) in enumerate(orbit))
    img = Matrix{Int32}(undef, k, nG)
    @inbounds for e in 1:nG, j in 1:k
        s, m2 = act_ps(ps[e], ss[e], orbit[j], w)
        q = get(pos, m2, 0)
        q == 0 && error("isotypic_blocks: orbit not closed (internal error)")
        img[j, e] = s * q
    end
    return img
end

# Reynolds(e_a vᵀ) : span(O) → span(R), a = first monomial of R (images `ra`)
function _wd_intertwiner(ra::AbstractVector{Int32}, kR::Int, img::Matrix{Int32}, v::Vector{Float64})
    k, nG = size(img)
    Bm = zeros(kR, k)
    @inbounds for e in 1:nG
        r = ra[e]; row = abs(r); sr = r > 0 ? 1.0 : -1.0
        for j in 1:k
            q = img[j, e]
            Bm[row, abs(q)] += q > 0 ? sr * v[j] : -sr * v[j]
        end
    end
    Bm ./= nG
    return Bm
end

function _wd_central(img::Matrix{Int32}, cfun::Vector{Float64})
    k, nG = size(img)
    Z = zeros(k, k)
    @inbounds for e in 1:nG
        c = cfun[e]
        for j in 1:k
            q = img[j, e]
            Z[abs(q), j] += q > 0 ? c : -c
        end
    end
    return Z
end

function _wd_genmats(gps, orbit::Vector{PackedMono{B}}, w::GroupWork) where {B}
    k = length(orbit)
    pos = Dict(m => i for (i, m) in enumerate(orbit))
    out = Matrix{Float64}[]
    for (p, s) in gps
        P = zeros(k, k)
        for j in 1:k
            sg, m2 = act_ps(p, s, orbit[j], w)
            P[pos[m2], j] = sg
        end
        push!(out, P)
    end
    return out
end

_wd_cluster(λ::AbstractVector, tol) = begin
    groups = UnitRange{Int}[]
    a = 1
    for q in 2:length(λ)+1
        if q > length(λ) || λ[q] - λ[q-1] > tol
            push!(groups, a:q-1); a = q
        end
    end
    groups
end

# one candidate copy: complex k×d, with its class key
struct _WdPiece
    ω::ComplexF64
    t::Int                       # 1 real, 2 complex, 4 quaternionic
    V::Vector{Matrix{ComplexF64}} # 1 copy (real/complex) or 2 copies (quaternionic)
end

"Decompose one orbit span into real irreducibles, typed and split into complex copies. `nothing` on a failed random draw."
function _wd_orbit_pieces(img, Z, Pgens, rng)
    k, nG = size(img)
    v = randn(rng, k)
    A = zeros(k, k)
    @inbounds for e in 1:nG
        r = img[1, e]; row = abs(r); sr = r > 0 ? 1.0 : -1.0
        for j in 1:k
            q = img[j, e]
            A[row, abs(q)] += q > 0 ? sr * v[j] : -sr * v[j]
        end
    end
    A ./= nG
    return _wd_pieces(A, Z, Pgens)
end

function _wd_pieces(A, Z, Pgens)
    k = size(A, 1)
    nA = norm(A)
    nA > 0 || return nothing
    F = eigen(Symmetric(A + A'))
    scaleS = max(maximum(abs, F.values), floatmin())
    nZ = max(norm(Z), floatmin())
    pieces = _WdPiece[]
    for grp in _wd_cluster(F.values, 1e-8 * scaleS)
        W = F.vectors[:, grp]
        dW = length(grp)
        # invariance under the generators
        for P in Pgens
            PW = P * W
            norm(PW - W * (W' * PW)) <= 1e-7 * sqrt(dW) || return nothing
        end
        X = W' * A * W
        Xs = (X + X') / 2
        a = tr(Xs) / dW
        norm(Xs - a * I) <= 1e-7 * nA || return nothing            # reducible cluster
        K = (X - X') / 2
        M = W' * Z * W
        ωr = tr(M) / dW
        Km = (M - M') / 2
        ωi = sqrt(sum(abs2, Km) / dW)
        if ωi > 1e-7 * nZ / sqrt(k)
            iseven(dW) || return nothing
            Fh = eigen(Hermitian(im .* Km))
            d = dW ÷ 2
            Fh.values[d] < -0.5ωi && Fh.values[d+1] > 0.5ωi || return nothing
            V = W * Fh.vectors[:, 1:d]
            imag(tr(V' * Z * V)) > 0 || return nothing
            push!(pieces, _WdPiece(complex(ωr, ωi), 2, [V]))
        elseif norm(K) <= 1e-8 * nA
            push!(pieces, _WdPiece(complex(ωr), 1, [complex.(W)]))
        else
            dW % 4 == 0 || return nothing
            κ = sqrt(sum(abs2, K) / dW)
            Fh = eigen(Hermitian(im .* K))
            d = dW ÷ 2
            Fh.values[d] < -0.5κ && Fh.values[d+1] > 0.5κ || return nothing
            V = W * Fh.vectors[:, 1:d]
            push!(pieces, _WdPiece(complex(ωr), 4, [V, conj.(V)]))
        end
    end
    return pieces
end

mutable struct _WdClass
    ω::ComplexF64
    t::Int
    d::Int
    reforbit::Int
    refimg::Vector{Int32}
    Vref::Matrix{ComplexF64}
    copies::Vector{Tuple{Int,Matrix{ComplexF64}}}   # (orbit id, aligned V)
end

"""
    isotypic_blocks(G::SymGroup, basis; rng = MersenneTwister(1)) -> Vector{IsoBlock}

Symmetry-adapted (Wedderburn) decomposition of span(basis) under the signed
permutation group `G` (the basis must be closed under G up to sign). Every
G-invariant real symmetric PSD Gram matrix on the basis equals
Σ_b Σ_i f_b Re(U_{b,i} H_b U_{b,i}ᴴ) for PSD H_b and conversely (see file header).
Numerical (Float64); throws if a random draw cannot be validated.
"""
function isotypic_blocks(G::SymGroup, basis::Vector{PackedMono{B}}; rng::AbstractRNG = MersenneTwister(1)) where {B}
    N = length(basis)
    N == 0 && return IsoBlock[]
    gidx = Dict{PackedMono{B},Int}()
    for (i, m) in enumerate(basis)
        haskey(gidx, m) && throw(ArgumentError("isotypic_blocks: duplicate monomial $m in basis"))
        gidx[m] = i
    end
    els = elements(G)
    ps = [e[1] for e in els]; ss = [e[2] for e in els]
    nG = length(els)
    cfun = _wd_class_function(G, ps, ss, rng)
    gps = [_pad(g, G.nvars) for g in G.gens]
    w = GroupWork()

    # orbits
    orbits = Vector{Vector{PackedMono{B}}}()
    seen = falses(N)
    for i in 1:N
        seen[i] && continue
        o = Set{PackedMono{B}}()
        for e in 1:nG
            _, m2 = act_ps(ps[e], ss[e], basis[i], w)
            j = get(gidx, m2, 0)
            j == 0 && throw(ArgumentError("isotypic_blocks: basis not closed under the group ($(basis[i]) ↦ $m2)"))
            push!(o, m2)
        end
        orb = sort!(collect(o))
        for m in orb
            seen[gidx[m]] = true
        end
        push!(orbits, orb)
    end

    classes = _WdClass[]
    tolω(ω) = 1e-6 * max(1.0, abs(ω))
    for (oid, orb) in enumerate(orbits)
        k = length(orb)
        img = _wd_images(ps, ss, orb, w)
        Z = _wd_central(img, cfun)
        Pgens = _wd_genmats(gps, orb, w)
        pieces = nothing
        for attempt in 1:4
            pieces = _wd_orbit_pieces(img, Z, Pgens, rng)
            pieces === nothing || break
        end
        pieces === nothing && error("isotypic_blocks: could not decompose orbit of $(orb[1]) (size $k) into validated irreducibles")
        Bcache = Dict{Int,Matrix{Float64}}()
        for pc in pieces
            ci = findfirst(C -> abs(C.ω - pc.ω) <= tolω(pc.ω), classes)
            d = size(pc.V[1], 2)
            if ci !== nothing
                C = classes[ci]
                (C.t == pc.t && C.d == d) ||
                    error("isotypic_blocks: class key collision (ω = $(pc.ω)); retry with another rng")
            end
            for V in pc.V
                if ci === nothing
                    push!(classes, _WdClass(pc.ω, pc.t, d, oid, img[1, :], V, [(oid, V)]))
                    ci = length(classes)
                    continue
                end
                C = classes[ci]
                kR = length(orbits[C.reforbit])
                ok = false
                for attempt in 1:4
                    Bm = attempt == 1 ? get!(() -> _wd_intertwiner(C.refimg, kR, img, randn(rng, k)), Bcache, C.reforbit) :
                         _wd_intertwiner(C.refimg, kR, img, randn(rng, k))
                    T = C.Vref' * Bm * V
                    c2 = real(tr(T' * T)) / d
                    if c2 > (1e-6 * norm(Bm))^2 && norm(T' * T - c2 * I) <= 1e-6 * c2
                        Vn = V * (T' ./ sqrt(c2))
                        pc.t == 1 && (Vn = complex.(real.(Vn)))
                        push!(C.copies, (oid, Vn))
                        ok = true
                        break
                    end
                end
                ok || error("isotypic_blocks: Schur alignment failed for class ω = $(pc.ω) (orbit of $(orb[1]))")
            end
        end
    end

    out = IsoBlock[]
    for C in classes
        m = length(C.copies); d = C.d
        U = zeros(ComplexF64, N, m * d)
        for (c, (oid, V)) in enumerate(C.copies)
            rows = [gidx[x] for x in orbits[oid]]
            for i in 1:d
                U[rows, (i-1)*m+c] .= @view V[:, i]
            end
        end
        push!(out, IsoBlock(U, m, d, C.t != 1))
    end
    return out
end

"Quaternionic-type block (conj(U) spans the same isotypic space; complex-type blocks have conj(U) ⊥ U)."
isquaternionic(b::IsoBlock) = b.hermitian && norm(transpose(b.U) * b.U) > 0.5

"Real dimension of the isotypic subspace covered by `b`."
realdim(b::IsoBlock) = (b.hermitian && !isquaternionic(b) ? 2 : 1) * b.m * b.d

"""
    gram_projection(b::IsoBlock, Q) -> H

The block H_b reproducing the isotypic part of a G-invariant real symmetric Q:
H = (1/d) Σ_i U_iᴴ Q U_i for real and complex type, half of that for quaternionic
type (whose copies span both ρ and its conjugate twin).
"""
function gram_projection(b::IsoBlock, Q::AbstractMatrix)
    m, d = b.m, b.d
    H = zeros(ComplexF64, m, m)
    for i in 1:d
        Ui = @view b.U[:, (i-1)*m+1:i*m]
        H .+= Ui' * Q * Ui
    end
    H ./= d * (isquaternionic(b) ? 2 : 1)
    H = (H + H') / 2
    return b.hermitian ? H : real(H)
end
