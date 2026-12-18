module FourierHead

using JuMP, LinearAlgebra
include("LocalSOS.jl")
const LS = LocalSOS
const Q = LS.Q
const Mono = LS.Mono
const ENERGY = -1

bar(m, n) = sort!([k == ENERGY ? k : mod(-k, n) for k in m])
momentum(m, n) = mod(sum(k for k in m if k != ENERGY; init = 0), n)

function unstable_head(n, pairs; F = 8)
    growth(k) = F * (cospi(2k/n) - cospi(4k/n)) - 1
    # Include the mean and rank conjugate pairs by the real part of the eigenvalue.
    rank = sort(collect(1:fld(n, 2)); by = k -> (-growth(k), k))
    sort!(unique(vcat(0, rank[1:pairs], mod.(-rank[1:pairs], n))))
end

function addterm!(p, mon, c)
    p[mon] = get(p, mon, zero(c)) + c
end

"Scaled dynamics in complex Fourier variables and the lifted mean energy."
function field(n, F, roots, modes=0:n-1)
    D = [Dict{Mono,eltype(roots)}() for _ in ENERGY:n-1]
    for k in 0:n-1
        D[k+2][[k]] = -1
    end
    D[2][Int[]] = 1
    D[1][[ENERGY]] = -2
    D[1][[0]] = 1
    for k in modes, p in 0:n-1
        q = mod(k-p,n)
        c = F * (roots[mod(p-q, n)+1] - roots[mod(-2p-q, n)+1])
        addterm!(D[k+2], sort([p,q]), c)
    end
    D
end

function lie(m, D)
    R = Dict{Mono,valtype(eltype(D))}()
    for i in eachindex(m)
        other = m[eachindex(m) .!= i]
        for (b,c) in D[m[i]+2]
            addterm!(R, sort!(vcat(other,b)), c)
        end
    end
    R
end

function observable(n, roots, defect)
    P = Dict{Mono,eltype(roots)}()
    for k in 0:n-1
        if defect
            for j in 0:n-1
                addterm!(P, sort([j,k]), one(eltype(roots)))
            end
        else
            addterm!(P, sort([k,mod(-k,n)]), 2 - 2real(roots[k+1]))
        end
    end
    P
end

function energy_relation(n, T)
    P = Dict{Mono,T}([ENERGY] => -2)
    for k in 0:n-1
        addterm!(P, sort([k,mod(-k,n)]), one(T))
    end
    P
end

function dictionary(n, head, defect)
    P = vcat([[ENERGY], [ENERGY, ENERGY]], [[ENERGY,k] for k in head])
    append!(P, LS.monomials(head, 1:3))
    defect && append!(P, [[k] for k in 0:n-1 if k ∉ head])
    filter!(m -> defect || momentum(m,n) == 0, P)
end

function multiplier(n, head, defect)
    P = vcat([Int[], [ENERGY]], LS.monomials(head, 1:2))
    filter!(m -> defect || momentum(m,n) == 0, P)
end

function bases(n, head, defect)
    allmodes = collect(0:n-1)
    B = vcat([Int[], [ENERGY]], [[k] for k in allmodes],
             sort!(unique([sort([i,j]) for i in head for j in allmodes])))
    L = vcat([Int[]], [[k] for k in allmodes])
    function groups(b)
        defect && return [b]
        bins = [Mono[] for _ in 0:fld(n,2)]
        for m in b
            k = momentum(m,n)
            k <= fld(n,2) && push!(bins[k+1],m)
        end
        bins
    end
    [(b, g, !defect && mod(2(k-1),n) != 0)
     for (bins, g) in ((groups(B), Int[]), (groups(L), [ENERGY]))
     for (k,b) in enumerate(bins) if !isempty(b)]
end

# Each unordered conjugate pair of monomials needs only one complex row.
canonical(m, n) = !isless(bar(m,n), m)

function addaff!(rows, m, c, var)
    iszero(c) && return
    re, im = get!(() -> (AffExpr(0), AffExpr(0)), rows, m)
    if var === nothing
        add_to_expression!(re, real(c))
        add_to_expression!(im, imag(c))
    else
        add_to_expression!(re, real(c), var)
        add_to_expression!(im, imag(c), var)
    end
end

function adddecision!(f, model, n, monos)
    vars = Dict{Mono,Tuple{VariableRef,Union{Nothing,VariableRef}}}()
    for m in monos
        canonical(m,n) || continue
        a = @variable(model)
        mb = bar(m,n)
        b = m == mb ? nothing : @variable(model)
        vars[m] = (a,b)
        f(m,a,1)
        if b !== nothing
            f(mb,a,1)
            f(m,b,im)
            f(mb,b,-im)
        end
    end
    vars
end

function gram!(rows, model, n, B, g, paired, margin)
    d = length(B)
    # For an unpaired sector explicitly average the Gram polynomial with its conjugate.
    # Its basis is closed under conjugation, so this leaves the SOS cone unchanged.
    G = @variable(model, [1:d,1:d] in HermitianPSDCone())
    factor = paired ? 1.0 : 0.5
    for i in eachindex(B), j in eachindex(B)
        m = sort!(vcat(bar(B[i],n), B[j], g))
        mb = bar(m,n)
        for (mon, s) in ((m,1), (mb,-1))
            canonical(mon,n) || continue
            rg = AffExpr(0) + real(G[i,j])
            for (var, coef) in rg.terms
                addaff!(rows, mon, -factor*coef, var)
            end
            i == j && margin !== nothing && addaff!(rows, mon, -factor, margin)
            gi = AffExpr(0) + imag(G[i,j])
            for (var, coef) in gi.terms
                addaff!(rows, mon, -s*factor*coef*im, var)
            end
        end
    end
    G
end

"Solve a finite ring with an energy-lift multiplier and the nonnegative localiser E."
function solve(n, head; F = 8, defect = false, Ufix = nothing, threads = 4)
    @assert n >= 4 && 0 in head && all(k -> mod(-k,n) in head, head)
    roots = [cispi(2k/n) for k in 0:n-1]
    D = field(n,F,roots,defect ? (0:n-1) : head)
    E = energy_relation(n,ComplexF64)
    phi = observable(n,roots,defect)
    model = LS._jump_model(threads)
    @variable(model, U)
    margin = Ufix === nothing ? nothing : @variable(model, upper_bound = 1)
    rows = Dict{Mono,Tuple{AffExpr,AffExpr}}()
    addaff!(rows, Int[], 1, U)
    for (m,c) in phi
        canonical(m,n) && addaff!(rows, m, -c, nothing)
    end
    v = adddecision!(model, n, dictionary(n,head,defect)) do m, var, c
        for (b,f) in lie(m,D)
            canonical(b,n) && addaff!(rows, b, -c*f, var)
        end
    end
    mu = adddecision!(model, n, multiplier(n,head,defect)) do m, var, c
        for (b,e) in E
            mb = sort!(vcat(m,b))
            canonical(mb,n) && addaff!(rows, mb, c*e, var)
        end
    end
    blocks = bases(n,head,defect)
    grams = [gram!(rows,model,n,B,g,paired,margin) for (B,g,paired) in blocks]
    for (m,(re,impart)) in rows
        @constraint(model, re == 0)
        m == bar(m,n) || @constraint(model, impart == 0)
    end
    if Ufix === nothing
        @objective(model, Min, U)
    else
        @constraint(model, U == Ufix/F^2)
        @objective(model, Max, margin)
    end
    seconds = @elapsed optimize!(model)
    status = termination_status(model)
    sizes = [length(B) for (B,g,paired) in blocks]
    metadata = (; n, head, F, defect, status, sizes, rows = length(rows), seconds)
    has_values(model) || return (; metadata..., bound = NaN)
    values(v) = Dict(m => complex(value(a), b === nothing ? 0.0 : value(b)) for (m,(a,b)) in v)
    t = margin === nothing ? 0.0 : value(margin)
    matrices = [Matrix(value.(G)) + t * I for G in grams]
    (; metadata..., bound = F^2*value(U), t, v = values(v), mu = values(mu), matrices)
end

include("fourier_verify.jl")
include("fourier_uniform.jl")

end
