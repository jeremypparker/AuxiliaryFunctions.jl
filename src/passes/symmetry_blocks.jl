# Symmetry-adapted Gram blocks for declared *abelian* signed-permutation groups
# (e.g. the cyclic shift of Lorenz-96).
#
# For an abelian group G every complex irrep is a character χ. Each Gram basis
# (closed under G) splits orbit by orbit: on the span of one monomial orbit the
# generators act by commuting signed permutation matrices, whose joint
# eigenvectors are character vectors (one per character present). An invariant
# PSD Gram matrix is exactly Q = Σ_χ U_χ H_χ U_χ*, H_χ ⪰ 0 (Schur); for a
# non-real χ the conjugate block is H_χ̄ = conj(H_χ), so one Hermitian block
# stands for both (σ gets 2·Re).
#
# Because Q, the localisers and every reduced column are G-invariant (checked
# by CheckSymmetry), the identity only has to be matched on one representative
# monomial per orbit: c.info[:orbit_gens] tells the lowering to emit rows for
# orbit representatives only. Equality multipliers become invariant (orbit
# sums) in the lowering.
#
# Exact in exact arithmetic; the character vectors are computed in Float64
# (eigenvectors of a random combination of the orbit's generator matrices), so
# the emitted block-diagonalisation is numerical. Rows remain exact.

"Construct numerical character or Wedderburn Gram blocks for finite signed-permutation or linear symmetry groups."
Base.@kwdef struct SymmetryBlocks <: AbstractPass
    seed::Int = 3
end

"Do two signed permutations commute (on all variables)?"
function commute(g::SignedPerm, h::SignedPerm, nvars::Int)
    for i in 1:nvars
        m = PackedMono{16}(UInt128(i))
        s1, a = act(g, m); s2, b = act(h, a)
        t1, c = act(h, m); t2, d = act(g, c)
        (s1 * s2 == t1 * t2 && b == d) || return false
    end
    return true
end

_charkey(λ) = round(Int, mod(angle(λ) / (2π), 1.0) * 1_000_000) % 1_000_000

"Character-adapted vectors for one orbit: Dict(character key ⇒ unit vector on the orbit)."
function _orbit_characters(gens, orbit::Vector{PackedMono{B}}, rng) where {B}
    k = length(orbit)
    pos = Dict(m => i for (i, m) in enumerate(orbit))
    Ps = Matrix{Float64}[]
    for g in gens
        P = zeros(k, k)
        for (j, m) in enumerate(orbit)
            s, m2 = act(g, m)
            P[pos[m2], j] = s
        end
        push!(Ps, P)
    end
    if k == 1
        key = Tuple(_charkey(P[1, 1] + 0im) for P in Ps)
        return Dict(key => ComplexF64[1.0])
    end
    r = randn(rng, length(Ps))
    C = sum(r[j] * Ps[j] for j in eachindex(Ps))
    F = eigen(C)
    out = Dict{Any,Vector{ComplexF64}}()
    for q in 1:k
        v = F.vectors[:, q]
        v ./= norm(v)
        key = Tuple(_charkey(dot(v, P * v)) for P in Ps)
        if all(kk -> kk == 0 || kk == 500_000, key)      # real character: make v real
            i = argmax(abs.(v))
            v .*= conj(v[i]) / abs(v[i])
            v = complex.(real.(v))
            v ./= norm(v)
        end
        haskey(out, key) && error("SymmetryBlocks: repeated character in one orbit (group not abelian?)")
        out[key] = v
    end
    return out
end

_conjkey(key) = Tuple(k == 0 ? 0 : 1_000_000 - k for k in key)

function _adapt_block(blk::GramBlock{B}, gens, rng) where {B}
    # close the basis under the group
    closed = Set(blk.basis)
    for m in blk.basis
        o, _ = mono_orbit(gens, m)
        union!(closed, keys(o))
    end
    basis = sort!(collect(closed))
    idx = Dict(m => i for (i, m) in enumerate(basis))
    seen = Set{PackedMono{B}}()
    cols = Dict{Any,Vector{Vector{Tuple{Int,ComplexF64}}}}()
    for m in basis
        m in seen && continue
        o, _ = mono_orbit(gens, m)
        orbit = sort!(collect(keys(o)))
        union!(seen, orbit)
        for (key, v) in _orbit_characters(gens, orbit, rng)
            entries = [(idx[orbit[i]], v[i]) for i in eachindex(v) if abs(v[i]) > 1e-14]
            push!(get!(() -> Vector{Vector{Tuple{Int,ComplexF64}}}(), cols, key), entries)
        end
    end
    out = GramBlock{B}[]
    done = Set{Any}()
    for key in sort!(collect(keys(cols)))
        key in done && continue
        ck = _conjkey(key)
        isreal_ = ck == key
        push!(done, key); push!(done, ck)
        vs = cols[key]
        I = Int[]; J = Int[]; V = ComplexF64[]
        for (j, entries) in enumerate(vs), (i, x) in entries
            push!(I, i); push!(J, j); push!(V, x)
        end
        U = sparse(I, J, V, length(basis), length(vs))
        push!(out, GramBlock{B}(blk.localiser, basis, U, !isreal_))
    end
    return out
end

"Isotypic (Wedderburn) blocks for a general signed-permutation group."
function _adapt_block_general(blk::GramBlock{B}, G::SymGroup, rng) where {B}
    closed = Set(blk.basis)
    w = GroupWork()
    for m in blk.basis, k in eachindex(G.perms)
        push!(closed, act_ps(G.perms[k], G.lifts[k], m, w)[2])
    end
    basis = sort!(collect(closed))
    out = GramBlock{B}[]
    for ib in isotypic_blocks(G, basis; rng = rng)
        size(ib.U, 2) == 0 && continue
        U = sparse(ib.U)
        droptol!(U, 1e-13)
        push!(out, GramBlock{B}(blk.localiser, basis, U, ib.hermitian, ib.d))
    end
    return out
end

function run_pass!(p::SymmetryBlocks, ir::ProblemIR{T,B}) where {T,B}
    @_timed_pass ir passname(p) begin
        gens = ir.symmetries
        if has_linear_action(gens)
            linear_symmetry_blocks!(ir, MersenneTwister(p.seed))
        elseif isempty(gens) || all(is_diagonal, gens)
            ("skipped (no permutation symmetry declared)", (;))
        else
            gens = SignedPerm[gens...]
            abelian = all(commute(g, h, ir.nvars) for g in gens, h in gens)
            G = nothing
            rng = MersenneTwister(p.seed)
            before = Int[]; after = Int[]
            for c in ir.conditions
                c.sense == :ge || continue
                isempty(c.blocks) && isempty(c.eqmults) && continue
                append!(before, blocksize(b) for b in c.blocks)
                nb = GramBlock{B}[]
                if abelian
                    for blk in c.blocks
                        append!(nb, _adapt_block(blk, gens, rng))
                    end
                else
                    G = get(c.info, :orbit_group, nothing)
                    G === nothing && (G = SymGroup(gens; nvars = ir.nvars))
                    for blk in c.blocks
                        append!(nb, _adapt_block_general(blk, G, rng))
                    end
                end
                c.blocks = nb
                # close equality-multiplier bases under the group (lowering uses orbit sums)
                c.eqmults = [sort!(collect(union(Set(b), (keys(mono_orbit(gens, m)[1]) for m in b)...))) for b in c.eqmults]
                c.info[:orbit_gens] = gens
                append!(after, (b.hermitian ? 2 : 1) * blocksize(b) for b in nb)
            end
            ("$(summarize_blocks(before)) → $(summarize_blocks(after)) (real sizes$(abelian ? "" : ", non-abelian isotypic")), rows on orbit representatives",
                (; before, after))
        end
    end
end
