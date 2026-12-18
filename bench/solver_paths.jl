# Solver-path measurement for large SOS programs (one shifted-spectrum feasibility SDP of P8).
#
#   julia --project=<env> -t 8 bench/solver_paths.jl INSTANCE SOLVER [key=value ...]
#
# INSTANCE: A (k=1, degx=2, β=1.0), B (k=2, degx=2, β=1.5), C (k=3, degx=2, β=2.0), or
#           custom via k=, degx=, beta= keys.
# SOLVER:   mosek | mosek_dual | scs | scs_indirect | cosmo | clarabel | hypatia | loraine_dual
# keys:     eps=1e-5 (SCS/COSMO tolerances), maxit=..., tl=1200 (time limit, s), threads=8,
#           out=<file> (append one TSV result line), kit=1 (Loraine: 1 = CG, 0 = direct)
#
# The environment needs AuxiliaryFunctions plus whichever solver packages are used; solver
# packages are loaded per SOLVER (top level, before main) so a missing one only breaks its own value.
# Prints one line `RESULT\t...` with status, margin, wall/solve time, maxrss, per-condition
# residual and min eigenvalue from certificate_check, and iterations.
# Run one process at a time under an external memory guard (MOSEK's dense Schur complement
# grows as rows², so large instances can exhaust memory quickly).

const WT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(WT, "examples", "auxfn", "lyapunov_hamiltonian.jl"))
using JuMP, Printf
import MathOptInterface as MOI

const INSTANCES = Dict("A" => (k = 1, degx = 2, beta = 1.0),
                       "B" => (k = 2, degx = 2, beta = 1.5),
                       "C" => (k = 3, degx = 2, beta = 2.0))

function parse_kv(args)
    d = Dict{String,String}()
    for a in args
        k, v = split(a, "="; limit = 2)
        d[k] = v
    end
    return d
end

getf(d, k, def) = haskey(d, k) ? parse(Float64, d[k]) : Float64(def)
geti(d, k, def) = haskey(d, k) ? parse(Int, d[k]) : Int(def)

"(optimizer, configure) for solver `name` with options `o` (Dict of strings)."
function make_solver(name::AbstractString, o)
    tl = getf(o, "tl", 1200)
    threads = geti(o, "threads", 8)
    verbose = m -> JuMP.unset_silent(m)
    if name == "mosek" || name == "mosek_dual"
        opt = name == "mosek" ? MosekTools.Optimizer : Dualization.dual_optimizer(MosekTools.Optimizer)
        cfg = m -> begin
            verbose(m)
            set_attribute(m, "MSK_IPAR_NUM_THREADS", threads)
            set_time_limit_sec(m, tl)
        end
        return opt, cfg
    elseif name == "scs" || name == "scs_indirect"
        eps = getf(o, "eps", 1e-5)
        cfg = m -> begin
            verbose(m)
            set_attribute(m, "eps_abs", eps)
            set_attribute(m, "eps_rel", eps)
            set_attribute(m, "max_iters", geti(o, "maxit", 1_000_000))
            set_attribute(m, "time_limit_secs", tl)
            name == "scs_indirect" && set_attribute(m, "linear_solver", SCS.IndirectSolver)
        end
        return SCS.Optimizer, cfg
    elseif name == "cosmo"
        eps = getf(o, "eps", 1e-5)
        cfg = m -> begin
            verbose(m)
            set_attribute(m, "eps_abs", eps)
            set_attribute(m, "eps_rel", eps)
            set_attribute(m, "max_iter", geti(o, "maxit", 100_000))
            set_attribute(m, "time_limit", tl)
        end
        return COSMO.Optimizer, cfg
    elseif name == "clarabel"
        cfg = m -> begin
            verbose(m)
            set_time_limit_sec(m, tl)
        end
        return Clarabel.Optimizer, cfg
    elseif name == "hypatia"
        cfg = m -> begin
            verbose(m)
            set_time_limit_sec(m, tl)
        end
        return Hypatia.Optimizer, cfg
    elseif name == "loraine_dual"
        cfg = m -> begin
            verbose(m)
            set_attribute(m, "kit", geti(o, "kit", 1))
            set_attribute(m, "maxit", geti(o, "maxit", 200))
            haskey(o, "eps") && set_attribute(m, "eDIMACS", getf(o, "eps", 1e-7))
            haskey(o, "tol_cg") && set_attribute(m, "tol_cg", getf(o, "tol_cg", 1e-2))
            haskey(o, "preconditioner") && set_attribute(m, "preconditioner", geti(o, "preconditioner", 1))
        end
        return Dualization.dual_optimizer(Loraine.Optimizer), cfg
    end
    error("unknown solver $name")
end

function iterations(m)
    b = JuMP.backend(m)
    for attr in (MOI.BarrierIterations(), MOI.SimplexIterations())
        try
            return Int(MOI.get(b, attr))
        catch
        end
    end
    try
        return Int(MOI.get(b, SCS.ADMMIterations()))
    catch
    end
    return -1
end

function main(args)
    inst, solver = args[1], args[2]
    o = parse_kv(args[3:end])
    base = get(INSTANCES, inst, (k = 1, degx = 2, beta = 1.0))
    k, degx, β = geti(o, "k", base.k), geti(o, "degx", base.degx), getf(o, "beta", base.beta)
    tstart = time()
    P = lyapunov_hamiltonian(; k = k, degx = degx, degz = 0)
    setup, info = ham_shifted_setup(P, (mball = true,))
    optimizer, configure = make_solver(solver, o)
    res = shifted_feasibility(setup, β; optimizer, configure)
    wall = time() - tstart
    m = res.model
    cp = AuxiliaryFunctions.compiled(m)
    sizes = join([@sprintf("%s:%d rows, max block %d, %d blocks", c.name, c.nrows, maximum(c.blocks; init = 0),
                           length(c.blocks)) for c in cp.conditions], "; ")
    soltime = try JuMP.solve_time(m) catch; NaN end
    margin = JuMP.has_values(m) ? JuMP.value(JuMP.variable_by_name(m, "margin")) : NaN
    chk = JuMP.has_values(m) ? certificate_check(m) : NamedTuple[]
    chkstr = join([@sprintf("%s res %.1e eig %.1e gmax %.1e", c.name, c.max_residual, c.min_eig, c.max_gram)
                   for c in chk], ", ")
    pobj = try JuMP.objective_value(m) catch; NaN end
    dobj = try JuMP.dual_objective_value(m) catch; NaN end
    line = join(Any[inst, solver, join(args[3:end], ","), string(res.status),
                    string(JuMP.primal_status(m)), res.solved, @sprintf("%.6e", margin),
                    @sprintf("%.6e", pobj), @sprintf("%.6e", dobj),
                    @sprintf("%.1f", wall), @sprintf("%.1f", soltime), iterations(m),
                    @sprintf("%.2f", Sys.maxrss() / 2^30), chkstr, sizes], "\t")
    println("RESULT\t", line)
    haskey(o, "out") && open(io -> println(io, line), o["out"], "a")
    return nothing
end

# load only the packages the chosen solver needs (top level, so main runs in a world that sees them)
if !isinteractive() && length(ARGS) >= 2
    let s = ARGS[2]
        s in ("mosek", "mosek_dual") && @eval import MosekTools
        s in ("mosek_dual", "loraine_dual") && @eval import Dualization
        startswith(s, "scs") && @eval import SCS
        s == "cosmo" && @eval import COSMO
        s == "clarabel" && @eval import Clarabel
        s == "hypatia" && @eval import Hypatia
        s == "loraine_dual" && @eval import Loraine
    end
    Base.invokelatest(main, ARGS)
end
