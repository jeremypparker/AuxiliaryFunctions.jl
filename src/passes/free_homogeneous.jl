# Pass: rectangular Gram bases for conditions homogeneous in their free variables.
#
# A condition on a set whose localisers/equalities do not involve some variables W
# ("free" variables, e.g. a linear fibre w) and whose support rows all have the same
# degree 2s in W can only be certified by squares of polynomials of exact W-degree s
# (Newton polytope in the W-directions: the generators have weight 0 there). The
# default GramBasis would use full Putinar bases in all variables, which for a
# shifted-spectrum condition (rows quadratic in a 14-dimensional fibre) is C(20,3)
# instead of 20·14. This pass marks such conditions `info[:structured]`, so
# `structured_gram_bases` (passes/ideals.jl) builds b(x) ⊗ w^{=s}. Exact.

"""
Mark conditions homogeneous of even degree in variables absent from their
domain generators. Run before [`GramBasis`](@ref) to restrict the Gram bases
to half that degree in those variables.
"""
struct FreeHomogeneous <: AbstractPass end

function run_pass!(p::FreeHomogeneous, ir::ProblemIR{T,B}) where {T,B}
    @_timed_pass ir passname(p) begin
        done = String[]
        for c in ir.conditions
            (c.sense == :ge && !get(c.info, :structured, false)) || continue
            S = support(c)
            (isempty(S) || (isempty(c.localisers) && isempty(c.equalities))) && continue   # free: Newton already
            setvars = Set{Int}()
            for g in vcat(c.localisers, c.equalities)
                union!(setvars, variables(g))
            end
            free = Set(v for v in condition_vars(c) if !(v in setvars))
            isempty(free) && continue
            fdeg(m) = count(in(free), indices(m))
            d = fdeg(first(S))
            (d > 0 && iseven(d) && all(m -> fdeg(m) == d, S)) || continue
            c.info[:structured] = true
            push!(done, "$(c.name) (free degree $d)")
        end
        (isempty(done) ? "none" : "structured " * join(done, ", "), (; done))
    end
end
