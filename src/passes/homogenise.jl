# Pass 4 (fibres): homogenisation of conditions on a sphere (report 14 §1).
#
# A condition "p ≥ 0 on K × {Σ_{i∈Z} z_i² = 1}" whose polynomial is even in the
# sphere variables Z (and whose other generators do not involve Z) is replaced
# by the homogeneous biform
#
#     P = Σ_j p_j · q^{(D−j)/2},      q = Σ_{i∈Z} z_i²,  D = max_j j,
#
# where p_j is the part of z-degree j. P = p on the sphere and P is homogeneous
# of even degree D in z, so "p ≥ 0 on K × S" ⇔ "P ≥ 0 on K × R^m": the sphere
# equality and its free multiplier disappear *exactly*. For a degree-0 ansatz
# V = P_V/q^r and the projected field this produces R = B q^{r+1} − a q^r −
# q·DP_V + 2r·a·P_V. The Gram bases are then rectangular, b(x) ⊗ z^{=D/2}
# (`structured_gram_bases`), as in report 14.
#
# This pass applies an exact *row transform* (C ← R·C, A ← R·A, monos ← new
# rows): it changes the certificate cone to an equivalent one, so it is an
# allowed exception to "never rewrite C". The transform is recorded in
# c.info[:row_transforms] for the verifier: the original identity is the
# homogenised one modulo (q − 1).

"Homogenize eligible even conditions on a sphere. Set `extra` to multiply the result by additional powers of the squared norm."
Base.@kwdef struct Homogenise <: AbstractPass
    extra::Int = 0          # extra powers of q (certificate q^extra·P; s ≥ r+1 in report 14)
end

"Sphere variables Z if h = ±(1 − Σ_{i∈Z} z_i²), else nothing."
function sphere_vars(h::SPoly{T,B}) where {T,B}
    c0 = h[one(PackedMono{B})]
    (c0 == 1 || c0 == -1) || return nothing
    Z = Int[]
    for (m, c) in h.terms
        isconstant(m) && continue
        ex = exponents(m)
        (length(ex) == 1 && ex[1][2] == 2 && c == -c0) || return nothing
        push!(Z, ex[1][1])
    end
    isempty(Z) && return nothing
    return sort!(Z)
end

_orbit_symmetry(ir::ProblemIR) = !has_linear_action(ir.symmetries) && any(g -> !is_diagonal(g), ir.symmetries)

"Row transform: new rows = Σ_r (poly_r) ⊗ old row r; returns (monos′, R) with R sparse (new × old)."
function _row_transform(monos::Vector{PackedMono{B}}, polys::Vector{SPoly{T,B}}) where {T,B}
    rowid = Dict{PackedMono{B},Int}()
    newm = PackedMono{B}[]
    I = Int[]; J = Int[]; V = T[]
    for (r, p) in enumerate(polys), (m, c) in p.terms
        i = get!(rowid, m) do
            push!(newm, m); length(newm)
        end
        push!(I, i); push!(J, r); push!(V, c)
    end
    return newm, sparse(I, J, V, length(newm), length(monos))
end

function apply_row_transform!(c::ConditionIR{T,B}, polys::Vector{SPoly{T,B}}, record) where {T,B}
    newm, R = _row_transform(c.monos, polys)
    c.C = dropzeros!(R * c.C)
    c.A = dropzeros!(R * c.A)
    if haskey(c.info, :param_A)
        c.info[:param_C] = dropzeros!(R * c.info[:param_C])
        c.info[:param_A] = dropzeros!(R * c.info[:param_A])
    end
    c.monos = newm
    push!(get!(() -> Any[], c.info, :row_transforms), record)
    return c
end

function run_pass!(p::Homogenise, ir::ProblemIR{T,B}) where {T,B}
    @_timed_pass ir passname(p) begin
        done = String[]; skipped = String[]
        for c in ir.conditions
            c.sense == :ge || continue
            cands = findall(h -> sphere_vars(h) !== nothing, c.equalities)
            isempty(cands) && continue
            if _orbit_symmetry(ir)
                push!(skipped, c.name * " (non-diagonal symmetry)")
                continue
            end
            # the first sphere equality the condition is even in, whose variables no other generator uses
            rows = support_rows(c)
            k = findfirst(cands) do k
                Zs = Set(sphere_vars(c.equalities[k]))
                others = [c.localisers; c.equalities[setdiff(eachindex(c.equalities), k)]]
                all(g -> all(edge -> (first(edge) in Zs) == (last(edge) in Zs), action_edges(g)), ir.symmetries) &&
                    !any(g -> any(in(Zs), variables(g)), others) &&
                    !any(r -> isodd(count(in(Zs), indices(c.monos[r]))), rows)
            end
            if k === nothing
                push!(skipped, c.name * " (odd in sphere variables, mixed by symmetry, or used by other generators)")
                continue
            end
            k = cands[k]
            Z = sphere_vars(c.equalities[k])
            Zs = Set(Z)
            zdeg(m) = count(in(Zs), indices(m))
            allrows = unique(rowvals(c.C))
            haskey(c.info, :param_C) && (allrows = unique(vcat(allrows, rowvals(c.info[:param_C]))))
            D = maximum((zdeg(c.monos[r]) for r in allrows); init = 0)
            D = 2 * cld(D, 2) + 2 * p.extra
            qz = SPoly{T,B}()
            for v in Z
                addto!(qz.terms, mono(PackedMono{B}, v, v), one(T))
            end
            qpow = [qz^j for j in 0:D÷2]
            w = MonoWork()
            polys = map(c.monos) do m
                j = zdeg(m)
                e = isodd(j) ? (D - 1 - j) ÷ 2 : (D - j) ÷ 2
                out = SPoly{T,B}()
                for (mq, cq) in qpow[e+1].terms
                    addto!(out.terms, monomul(m, mq, w), cq)
                end
                out
            end
            apply_row_transform!(c, polys, (:homogenise, Z, D))
            deleteat!(c.equalities, k)
            c.info[:homogeneous] = (vars = Z, degree = D)
            c.info[:structured] = true
            push!(done, "$(c.name): z-degree $D")
        end
        summary = isempty(done) && isempty(skipped) ? "no sphere conditions" :
                  join([done; ["skipped " * s for s in skipped]], "; ")
        (summary, (; done, skipped))
    end
end
