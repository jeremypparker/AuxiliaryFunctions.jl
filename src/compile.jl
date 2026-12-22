# JuMP attachment, the compile driver and result queries.

"""
    AuxModel(optimizer = nothing; add_bridges = true, top_kernel = true) -> JuMP.Model

An ordinary JuMP model carrying an operator-level `AuxProblem` in
`model.ext[:aux]`. Conditions are compiled to a reduced conic program inside
the optimize hook (or explicitly with `compile!`).
Set `top_kernel = false` to disable the certified pre-build restriction of
eligible polynomial ansätze (see [Leading-degree kernels](@ref)).
"""
function AuxModel(optimizer = nothing; add_bridges::Bool = true, top_kernel::Bool = true)
    m = optimizer === nothing ? JuMP.Model() : JuMP.Model(optimizer; add_bridges = add_bridges)
    m.ext[:aux] = AuxProblem()
    m.ext[:aux].options[:top_kernel] = top_kernel
    JuMP.set_optimize_hook(m, _aux_optimize_hook)
    return m
end

function _aux_optimize_hook(m::JuMP.Model; kwargs...)
    p = aux(m)
    p.compiled === nothing && compile!(m)
    refresh_bilinear!(m)                     # parameter values → coupling coefficients (model/quad.jl)
    JuMP.optimize!(m; ignore_optimize_hook = true, kwargs...)
    # rescale-and-retry from the stalled iterate (src/rescale.jl)
    for _ in 1:get(p.options, :rescale_retries, _default_rescale_retries(p))
        st = JuMP.termination_status(m)
        (st in _RETRY_STATUSES && JuMP.has_values(m)) || break
        cp = p.compiled
        u = try
            retry_scales(cp)
        catch
            break
        end
        all(iszero, u) && break
        relower!(m, u; reason = string(st))
        JuMP.optimize!(m; ignore_optimize_hook = true, kwargs...)
    end
    # rows dropped as dependent mod p must hold on the solution (src/replay.jl)
    if JuMP.has_values(m)
        rp = replay_dropped(m)
        p.options[:dropped_replay] = rp
        if !rp.ok
            ir = p.compiled.ir
            @warn "a row dropped as dependent mod p is violated ($(rp.worst), relative residual " *
                  "$(round(rp.max_rel; sigdigits = 3))): re-lowering with every row kept"
            ir.options[:drop_dependent_rows] = false
            relower!(m, zeros(Int, ir.nvars); reason = "dropped-row replay", pass = "KeepDependentRows")
            JuMP.optimize!(m; ignore_optimize_hook = true, kwargs...)
            p.options[:dropped_replay] = replay_dropped(m)
        end
    end
    return nothing
end

"""
    compile_ir(m; T = Rational{Int}, passes = nothing, top_kernel = ...) -> ProblemIR

Build the exact IR and run the pass pipeline without touching the JuMP model.
Coefficients start in checked `Rational{Int}`; on overflow the whole build is
redone in `Rational{BigInt}`.
The `top_kernel` keyword overrides the model's pre-build setting for this call.
"""
function compile_ir(m; T::Type = Rational{Int}, passes = nothing,
        top_kernel::Bool = get(aux(m).options, :top_kernel, true))
    p = aux(m)
    B = choose_width(p)
    pl = passes !== nothing ? passes : p.passes !== nothing ? p.passes : default_passes()
    try
        ir = build_ir(p, T, PackedMono{B}; top_kernel)
        run_passes!(ir, pl)
        return ir
    catch e
        if T !== Rational{BigInt} && (e isa OverflowError || e isa InexactError)
            return compile_ir(m; T = Rational{BigInt}, passes, top_kernel)
        end
        rethrow()
    end
end

"""
    compile!(m) -> CompiledProblem

Compile the aux problem: build IR, run passes, lower to MOI. Called
automatically by `optimize!`.
"""
function compile!(m::JuMP.Model; kwargs...)
    p = aux(m)
    p.compiled === nothing || return p.compiled
    t0 = time_ns()
    ir = compile_ir(m; kwargs...)
    tb = (time_ns() - t0) / 1e9
    z, Hf, lowered, tl = lower!(m, ir)
    post_lower!(m, ir, lowered)              # PSD-matrix faces, Gram normalisation (model/quad.jl)
    p.compiled = CompiledProblem(ir, z, Hf, lowered, tb, tl, coefftype(ir))
    return p.compiled
end

"Return the compiled problem attached to `m`, or `nothing` before compilation."
compiled(m) = aux(m).compiled

# ------------------------------------------------------------------ parametric conditions

function _condition_index(m, name::AbstractString)
    i = findfirst(c -> c.name == name, aux(m).conditions)
    i === nothing && throw(ArgumentError("no condition named $(repr(name))"))
    return i
end

function _condition_index(m, r::AuxConditionRef)
    r.model === m || throw(ArgumentError("condition belongs to a different model"))
    return r.index
end

function _condition_parameter_ref(m, i)
    c = aux(m).conditions[i]
    c.parametric === nothing && throw(ArgumentError("condition $(repr(c.name)) is not parametric"))
    return c.theta
end

"Current parameter θ of a parametric condition (by name or `AuxConditionRef`)."
condition_parameter(m, c) = _condition_parameter_ref(m, _condition_index(m, c))[]

"""
    set_condition_parameter!(m, c, θ)

Set θ of the parametric condition `c` (name or `AuxConditionRef`; see `condition!`).
Before compilation this stores θ. After compilation it also updates the affected
coefficient-matching rows in place. The current parameter survives re-lowering.
"""
function set_condition_parameter!(m, c, θ::Real)
    i = _condition_index(m, c)
    current = _condition_parameter_ref(m, i)
    θf = Float64(θ)
    isfinite(θf) || throw(ArgumentError("condition parameter must be finite in Float64"))
    θq = exact(θ)
    current[] == θq && return
    cp = compiled(m)
    if cp !== nothing
        lc = cp.conditions[i]
        lc.param === nothing || _apply_param!(m, lc.constraint, lc.param, θf)
    end
    current[] = θq
    return
end

# ------------------------------------------------------------------ results

"""
Numerical value of a function-valued decision: an expanded Float64 polynomial
in the model variables. Callable as `Vv(x)` with the full variable vector
(states, then time), or `Vv(t, x)` for time-dependent functions.
"""
struct AuxFunctionValue
    name::Symbol
    poly::SPoly{Float64,16}
    nvars::Int
    tvar::Int
end
(v::AuxFunctionValue)(x::AbstractVector) = evaluate(v.poly, x)
function (v::AuxFunctionValue)(t::Number, x::AbstractVector)
    v.tvar == 0 && throw(ArgumentError("function has no time variable"))
    y = zeros(Float64, v.nvars)
    y[1:length(x)] .= x
    y[v.tvar] = t
    return evaluate(v.poly, y)
end
"""
    coefficients(value(V))

Return the numerical polynomial coefficients of a solved auxiliary function.
Each key lists the variable indices in a monomial with repetition.
For example, `[1, 1, 2]` represents x₁²x₂ and the empty list represents the constant.
"""
coefficients(v::AuxFunctionValue) = Dict(indices(m) => c for (m, c) in v.poly.terms)
Base.show(io::IO, v::AuxFunctionValue) = print(io, "AuxFunctionValue ", v.name, " with ", length(v.poly), " terms")

"Reduced decision values z* (with the leading 1)."
function _zvalues(cp::CompiledProblem; result::Int = 1)
    return vcat(1.0, [JuMP.value(zj; result = result) for zj in cp.z])
end

"""
    value(V::AuxFunctionRef) -> AuxFunctionValue

Recover V = Σ_k d_k e_k(x) with d = H [1; z*], expanded in Float64.
"""
function JuMP.value(r::AuxFunctionRef; result::Int = 1)
    p = r.f.problem::AuxProblem
    cp = p.compiled
    cp === nothing && throw(ArgumentError("model not compiled/solved"))
    ir = cp.ir
    d = cp.H * _zvalues(cp; result = result)
    fn = ir.functions[r.f.id]
    out = SPoly{Float64,16}()
    for (k, di) in enumerate(fn.coords)
        iszero(d[di]) && continue
        e = element_poly(fn.table, k)
        for (m, c) in e.terms
            addto!(out.terms, repack(PackedMono{16}, m), d[di] * Float64(c))
        end
    end
    return AuxFunctionValue(r.f.name, out, ir.nvars, ir.tvar)
end

"""
    gram_values(m, i) -> Vector{Matrix{Float64}}

Read the numerical solver matrices for condition `i`, one per block.
If a Gram margin was used, add the margin times the identity to each
returned matrix to recover the represented Gram matrix.
"""
function gram_values(m, i::Int)
    cp = compiled(m)
    return [Q isa JuMP.VariableRef ? fill(JuMP.value(Q), 1, 1) : JuMP.value.(Q) for Q in cp.conditions[i].grams]
end

"""
    stats(m) -> NamedTuple

Size information about the compiled problem (for reports and benchmark rows):
`n_psd_blocks, max_block, n_rows, n_dropped, n_decisions, n_reduced, build_s, lower_s, coefftype, lossy`.
`lossy` lists the passes that may have weakened the bound (e.g. `TermSparsity` in `:chordal` mode).
`top_kernel` records the pre-build proof status, decision counts and timings.
"""
function stats(m)
    cp = compiled(m)
    cp === nothing && throw(ArgumentError("model not compiled"))
    bs = reduce(vcat, [c.blocks for c in cp.conditions]; init = Int[])
    return (n_psd_blocks = count(>(1), bs), n_scalar_blocks = count(==(1), bs),
        max_block = maximum(bs; init = 0),
        n_rows = sum(c.nrows for c in cp.conditions; init = 0),
        n_dropped = sum(c.ndropped for c in cp.conditions; init = 0),
        n_decisions = length(cp.ir.dec) - 1, n_reduced = nreduced(cp.ir),
        build_s = cp.build_seconds, lower_s = cp.lower_seconds, coefftype = cp.coefftype,
        lossy = lossy_passes(cp.ir), top_kernel = get(cp.ir.options, :top_kernel, nothing))
end

"Print a human-readable report of the compiled problem (IR, passes, block sizes)."
function report(io::IO, m)
    cp = compiled(m)
    if cp === nothing
        println(io, "not compiled")
        return
    end
    show(io, cp.ir)
    lp = lossy_passes(cp.ir)
    isempty(lp) || println(io, "  LOSSY passes (valid but possibly weaker bound): ", join(lp, ", "))
    for c in cp.conditions
        println(io, "  lowered ", c.name, ": ", c.nrows, " rows (", c.ndropped, " dependent dropped), blocks ",
            summarize_blocks(c.blocks))
    end
end
report(m) = report(stdout, m)
