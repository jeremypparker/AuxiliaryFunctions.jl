# Macro sugar over the function forms (secondary).
#
#   @state       m x  dyn                 # x = state!(m, dyn; name = :x)
#   @timevar     m t  T                   # t = time!(m, T; name = :t)
#   @auxfunction m V  ansatz              # V = auxfunction!(m, :V, ansatz)
#   @condition   m expr ≥ 0 [on S] [degree = D]
#   @condition(m, expr ≥ 0, on = S, degree = D)
#
# `@time` is not exported because it would clash with `Base.@time`; it is
# available qualified as `AuxiliaryFunctions.@time`.

"Bind `x` to the states of `dyn` with `@state m x dyn`. See [`state!`](@ref)."
macro state(m, x, dyn)
    return :($(esc(x)) = state!($(esc(m)), $(esc(dyn)); name = $(QuoteNode(x))))
end

"Bind `t` to the time variable with `@timevar m t T`. See [`time!`](@ref)."
macro timevar(m, t, T)
    return :($(esc(t)) = time!($(esc(m)), $(esc(T)); name = $(QuoteNode(t))))
end
macro time(m, t, T)
    return :($(esc(t)) = time!($(esc(m)), $(esc(T)); name = $(QuoteNode(t))))
end

"Declare `V` with `@auxfunction m V ansatz`. See [`auxfunction!`](@ref)."
macro auxfunction(m, V, ansatz)
    return :($(esc(V)) = auxfunction!($(esc(m)), $(QuoteNode(V)), $(esc(ansatz))))
end

"Add a condition with `@condition(m, expr ≥ 0, on = S, degree = D)`. See [`condition!`](@ref)."
macro condition(m, ex, args...)
    kws = Expr[]
    rest = collect(args)
    while !isempty(rest)
        a = popfirst!(rest)
        if a === :on
            isempty(rest) && error("@condition: `on` needs a set")
            push!(kws, Expr(:kw, :on, esc(popfirst!(rest))))
        elseif a isa Expr && (a.head === :(=) || a.head === :kw)
            push!(kws, Expr(:kw, a.args[1], esc(a.args[2])))
        else
            error("@condition: unexpected argument $a")
        end
    end
    ex2 = _rewrite_cmp(ex)
    return Expr(:call, :condition!, Expr(:parameters, kws...), esc(m), esc(ex2))
end
_rewrite_cmp(ex) = ex isa Expr && ex.head === :call && ex.args[1] === :≥ ? Expr(:call, :>=, ex.args[2:end]...) :
                   ex isa Expr && ex.head === :call && ex.args[1] === :≤ ? Expr(:call, :<=, ex.args[2:end]...) : ex
