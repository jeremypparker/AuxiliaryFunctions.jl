# The fixed operator set (toolchain_design §2), as exact kernels on polynomials.
#
# Every operator is linear and acts on one monomial at a time:
#     apply_mono!(acc, kernel, m, coef, w)      # acc += coef · op(x^m)
# Derivations (Lie, ∂t) additionally obey the product rule, which the column
# builder uses to memoise op(atom) for factored ansatz elements (E², b(t)·x^α).

abstract type AuxOperator end

"Lie derivative along the declared state dynamics."
struct LieOp <: AuxOperator end
"Partial derivative in the model's time variable."
struct DtOp <: AuxOperator end
"Substitute a constant for one variable: `at(e, t => t0)`."
struct AtOp <: AuxOperator
    var::Int
    value::QQ
end

is_derivation(::LieOp) = true
is_derivation(::DtOp) = true
is_derivation(::AtOp) = false

"Degree increase of the operator (upper bound)."
degree_shift(::LieOp, dyndeg::Int) = dyndeg - 1
degree_shift(::DtOp, ::Int) = -1
degree_shift(::AtOp, ::Int) = 0

# Compiled operator kernels -----------------------------------------------
struct LieKernel{K}
    dyn::K
end
struct DtKernel
    tvar::Int
end
struct SubstKernel{T}
    var::Int
    value::T
end

apply_mono!(acc, k::LieKernel, m, c, w) = lie_mono!(acc, k.dyn, m, c, w)
apply_mono!(acc, k::DtKernel, m, c, w) = diff_mono!(acc, k.tvar, m, c, w)
apply_mono!(acc, k::SubstKernel, m, c, w) = subst_mono!(acc, k.var, k.value, m, c, w)

"Apply an operator kernel to a polynomial."
function apply_op(k, p::SPoly{T,B}, w::MonoWork = MonoWork()) where {T,B}
    acc = Dict{PackedMono{B},T}()
    for (m, c) in p.terms
        apply_mono!(acc, k, m, c, w)
    end
    return SPoly{T,B}(acc)
end

"Lie derivative of `p` along compiled dynamics kernel `K`."
lie(K, p::SPoly) = apply_op(LieKernel(K), p)
