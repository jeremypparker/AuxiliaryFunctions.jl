# Compiler pass interface.
#
# A pass is any subtype of `AbstractPass` with a method
#
#     run_pass!(pass, ir::ProblemIR) -> nothing
#
# It may
#   * reparametrise the decisions with `reparametrize!(ir, K)` (exact K, K[1,:] = e₁ᵀ),
#   * set or split the Gram blocks `c.blocks` / free multiplier bases `c.eqmults`,
#   * change localisers / equalities of a condition,
#   * record anything in `c.info` / `ir.options`,
# and must call `log!(ir, name, seconds, summary; data...)` once.
#
# Passes must be *exact* (leave the optimum over the chosen cone unchanged) or
# be flagged lossy in their log record. See src/passes/README.md.

"Supertype for compiler passes. Extend [`run_pass!`](@ref) for a custom pass."
abstract type AbstractPass end
passname(p::AbstractPass) = string(nameof(typeof(p)))

"""
    default_passes()

The pass pipeline used by `compile!` unless `set_passes!` was called:

1. `CheckSymmetry`   — exact check that the declared symmetries hold on the IR;
   `Homogenise`      — conditions on a sphere |z| = 1, even in z: homogeneous biform, sphere
                       multiplier removed exactly (fibres, report 14 §1);
   `IdealReduce`     — equalities forming a Gröbner basis: normal forms instead of free multipliers;
2. `Cancellation`    — rows no Gram product can reach are linear constraints on the
                       decisions; solve them exactly (kernel reparametrisation);
3. `GramBasis`       — Newton-polytope half-degree bases (free conditions) or full
                       Putinar bases (conditions on sets);
4. `SymmetryBlocks`  — character or Wedderburn blocks for declared finite groups
                       (signed orbit rows or exact projected coefficient rows);
5. `SignBlocks`      — exact GF(2) sign-symmetry block-diagonalisation (unadapted conditions);
6. `Scaling`         — power-of-two variable scaling (exact congruence; conditioning);
7. `ForcedZeros`     — declared forced zeros (`forced_zeros!`), verified exactly; Gram bases
                       restricted to exact face bases (no-op without hints; runs on scaled coordinates);
8. `ParamFaces`      — exact faces of user PSD matrices exposed by eliminated rows (Q = N Q′ Nᵀ).
"""
default_passes() = AbstractPass[CheckSymmetry(), Homogenise(), IdealReduce(), Cancellation(), GramBasis(), SymmetryBlocks(), SignBlocks(), Scaling(),
    ForcedZeros(), ParamFaces()]

function run_passes!(ir::ProblemIR, passes)
    for p in passes
        run_pass!(p, ir)
    end
    return ir
end

macro _timed_pass(ir, name, body)
    quote
        local t0 = time_ns()
        local summary, data = $(esc(body))
        log!($(esc(ir)), $(esc(name)), (time_ns() - t0) / 1e9, summary; data...)
        nothing
    end
end
