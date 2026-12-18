module KolmoFourier

import JuMP
export FourierBox, monomials, invariant_basis, balances, derivative, mul, add!, solve_dictionary, full_kernel_checked

const Q = Rational{BigInt}
const Mono = Tuple{Vararg{Int}}
const Poly = Dict{Mono,Q}
const ν = Q(1, 30)

mono(xs) = Tuple(sort!(collect(Int, xs)))
conjugate(m) = Tuple(-j for j in reverse(m))
function add!(p::AbstractDict, m, c)
    iszero(c) && return p
    p[m] = get(p, m, zero(c)) + c
    iszero(p[m]) && delete!(p, m)
    return p
end
function mul(p, q)
    out = Poly()
    for (a, v) in p, (b, w) in q
        add!(out, mono((a..., b...)), v*w)
    end
    return out
end

struct FourierBox
    modes::Dict{Int,Tuple{Int,Int}}
    index::Dict{Tuple{Int,Int},Int}
    λ::Dict{Int,Int}
    field::Dict{Int,Poly}
end

function FourierBox(kx, ky)
    kx >= 1 && ky >= 4 || throw(ArgumentError("need kx >= 1 and ky >= 4"))
    half = [(x, y) for x in 0:kx for y in -ky:ky if (x, y) > (0, 0)]
    modes = Dict(s*i => (s*x, s*y) for (i, (x, y)) in enumerate(half) for s in (-1, 1))
    index = Dict(k => i for (i, k) in modes)
    λ = Dict(i => x^2+y^2 for (i, (x, y)) in modes)
    field = Dict(i => Poly((i,) => -ν*λ[i]) for i in keys(modes))
    for j in (-4, 4)
        field[index[(0, j)]][()] = -2
    end
    for (k, (x, y)) in modes, (i, (u, v)) in modes
        j = get(index, (x-u, y-v), 0)
        j > i && j != 0 || continue
        p, q = modes[j]
        add!(field[k], (i,j), -(u*q-v*p)*(inv(Q(λ[i]))-inv(Q(λ[j]))))
    end
    return FourierBox(modes, index, λ, field)
end

# Exact kernel ranks reported in agent report 07.
full_kernel_checked(kx,ky) = (kx,ky) in ((1,4),(2,4),(2,6),(4,4),(5,5),(6,6))

function monomials(ids, d)
    d == 0 && return Mono[()]
    result = Mono[]
    for (i, j) in enumerate(ids), m in monomials(view(ids, i:length(ids)), d-1)
        push!(result, (j, m...))
    end
    return result
end

charge(M, m) = (sum((M.modes[i][1] for i in m); init=0),
                 sum((M.modes[i][2] for i in m); init=0))
function invariant_basis(M, ids, degrees)
    basis = Poly[]
    for d in degrees, m in monomials(ids, d)
        x, y = charge(M, m)
        (x == 0 && y % 4 == 0) || continue
        r = mono(M.index[(-M.modes[i][1], M.modes[i][2])] for i in m)
        s = isodd(d + y ÷ 4) ? -1 : 1
        orbit = Poly()
        for (a, c) in ((m,1), (conjugate(m),1), (r,s), (conjugate(r),s))
            add!(orbit, a, Q(c))
        end
        !isempty(orbit) && m == minimum(keys(orbit)) || continue
        k = orbit[m]
        push!(basis, Poly(a => c/k for (a,c) in orbit))
    end
    return basis
end

function derivative(M, p)
    out = Poly()
    for (m,c) in p, (j,i) in enumerate(m)
        rest = (m[1:j-1]..., m[j+1:end]...)
        for (t,a) in M.field[i]
            add!(out, mono((rest..., t...)), c*a)
        end
    end
    return out
end

function balances(M)
    E = Poly((-i,i) => inv(Q(M.λ[i])) for i in keys(M.modes) if i > 0)
    Z = Poly((-i,i) => Q(1) for i in keys(M.modes) if i > 0)
    s = M.index[(0,4)]
    I = Poly((s,) => Q(-1,8), (-s,) => Q(-1,8))
    D = Poly(m => 2ν*c for (m,c) in Z)
    LE = copy(I)
    LZ = Poly(m => 16c for (m,c) in I)
    for (m,c) in D
        add!(LE, m, -c)
        add!(LZ, m, -M.λ[m[2]]*c)
    end
    return (; E,Z,I,D,LE,LZ)
end

function gram_blocks(M, ids)
    blocks = Dict{Tuple{Int,Int},Vector{Mono}}()
    for d in 0:2, m in monomials(ids, d)
        x, y = charge(M,m)
        push!(get!(() -> Mono[], blocks, (x, mod(y,4))), m)
    end
    return [blocks[k] for k in sort!(collect(keys(blocks))) if k <= (-k[1],mod(-k[2],4))]
end

function solve_dictionary(M, kind; optimizer, shell=16)
    ids = sort!(collect(keys(M.modes)))
    fr = invariant_basis(M, ids, 1:1)
    b = balances(M)
    totals = [mul(b.E,b.E), mul(b.E,b.Z), mul(b.Z,b.Z)]
    j = M.index[(0,4)]
    forced_shear = Poly((j,) => Q(1,2),(-j,) => Q(1,2))
    sens = [mul(b.E,forced_shear), mul(b.Z,forced_shear)]
    base = [fr; [b.E,b.Z]]
    if kind == :full
        kx, ky = maximum(first,values(M.modes)), maximum(last,values(M.modes))
        full_kernel_checked(kx,ky) || throw(ArgumentError("full quartic kernel unverified at ($kx,$ky)"))
        # The report-07 exact quartic kernel gives the three degree-four directions.
        basis = [invariant_basis(M, ids, 1:3); totals]
    elseif kind == :quadratic
        basis = base
    elseif kind == :sensor
        basis = [base; sens; totals]
    elseif kind == :head
        head = filter(i -> M.λ[i] <= shell, ids)
        basis = [base; sens; totals; invariant_basis(M, head, 2:3)]
    else
        throw(ArgumentError("unknown dictionary $kind"))
    end
    model = JuMP.Model(optimizer)
    JuMP.set_silent(model)
    build = @elapsed begin
        JuMP.@variable(model, L)
        JuMP.@variable(model, a[1:length(basis)])
        residual = Dict{Mono,JuMP.AffExpr}(() => -L)
        for (m,c) in b.D
            JuMP.add_to_expression!(get!(JuMP.AffExpr, residual, m), Float64(c))
        end
        for (j,p) in enumerate(basis), (m,c) in derivative(M,p)
            JuMP.add_to_expression!(get!(JuMP.AffExpr, residual, m), -Float64(c), a[j])
        end
        grams = Dict{Mono,JuMP.AffExpr}()
        blocks = gram_blocks(M,ids)
        for B in blocks
            n = length(B)
            G = JuMP.@variable(model, [1:n,1:n], PSD)
            for i in 1:n, j in 1:n
                m = mono((conjugate(B[i])..., B[j]...))
                JuMP.add_to_expression!(get!(JuMP.AffExpr, grams, m), 1.0, G[i,j])
            end
        end
        for m in union(keys(residual),keys(grams))
            JuMP.@constraint(model, get(residual,m,0.0) == get(grams,m,0.0))
        end
        JuMP.@objective(model, Max, L)
    end
    solve = @elapsed JuMP.optimize!(model)
    return (; L = JuMP.has_values(model) ? JuMP.value(L) : NaN,
            status=JuMP.termination_status(model), build, solve,
            nV=length(basis), block=maximum(length,blocks), rows=length(union(keys(residual),keys(grams))))
end

end
