# Replay of rows dropped by the lowering.
#
# `lower!` removes rows that are dependent *modulo p* (`independent_rows`). A mod-p
# dependence does not certify a rational one (rows (1, 1) and (1, 1 + p) agree mod p),
# so every dropped row is kept, unscaled, with the parameter parts of its coefficients,
# and re-evaluated on each solution at the current parameter values. If a dropped row
# is violated the optimize hook re-lowers with every row kept
# (`ir.options[:drop_dependent_rows] = false`) and solves again.

"""
    replay_dropped(m; rtol = 1e-6, atol = 1e-9) -> NamedTuple

Residuals of the rows dropped as mod-p dependent, on the current solution:
`(ok, nrows, max_rel, worst)`. `ok` means every dropped row holds to
`|r| ≤ atol + rtol·Σ|terms|`.
"""
function replay_dropped(m::JuMP.Model; rtol::Float64 = 1e-6, atol::Float64 = 1e-9)
    cp = compiled(m)
    cp === nothing && throw(ArgumentError("model not compiled"))
    n = 0; maxrel = 0.0; worst = ""; ok = true
    JuMP.has_values(m) || return (ok = true, nrows = 0, max_rel = NaN, worst = "no solution")
    cs = get(aux(m).options, :bilinear, BilinearCoupling[])
    coeff = [Float64(JuMP.parameter_value(c.param)) / c.scale for c in cs]
    cache = Dict{MOI.VariableIndex,Float64}()
    val(v) = get!(() -> JuMP.value(JuMP.VariableRef(m, v)), cache, v)
    for lc in cp.conditions
        d = lc.dropped
        d === nothing && continue
        for (o, row) in enumerate(d.rows)
            coef = Dict{Any,Float64}(v => c for (v, c) in row)
            for (_, e) in get(d.param, o, Dict{Int,Any}())
                coef[e.var] = e.base + sum((coeff[k] * p for (k, p) in e.pars); init = 0.0)
            end
            r = 0.0; s = 0.0
            for (v, c) in coef
                t = v === nothing ? c : c * val(v)
                r += t; s += abs(t)
            end
            n += 1
            rel = abs(r) / max(s, 1e-300)
            if rel > maxrel
                maxrel = rel; worst = "$(lc.name): row $(d.monos[o])"
            end
            abs(r) <= atol + rtol * s || (ok = false)
        end
    end
    return (ok = ok, nrows = n, max_rel = maxrel, worst = worst)
end

"True when every row dropped as mod-p dependent holds on the current solution."
dropped_rows_ok(m; kwargs...) = replay_dropped(m; kwargs...).ok
