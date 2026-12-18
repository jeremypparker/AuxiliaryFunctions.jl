import JuMP; using JuMP: optimizer_with_attributes; using MosekTools, Printf, LinearAlgebra
include("KolmoFourier.jl")
using .KolmoFourier
BLAS.set_num_threads(1)
opt = optimizer_with_attributes(MosekTools.Optimizer, "MSK_IPAR_NUM_THREADS" => 3,
    "MSK_DPAR_OPTIMIZER_MAX_TIME" => 180.0)
caps = isempty(ARGS) ? [(1,4),(2,4)] : [Tuple(parse.(Int,split(arg,','))) for arg in ARGS]
for (kx,ky) in caps
    M = FourierBox(kx,ky)
    b = balances(M)
    @assert derivative(M,b.E) == b.LE && derivative(M,b.Z) == b.LZ
    for (kind,shell) in ((:quadratic,0), (:sensor,0), (:head,5), (:head,10), (:head,17), (:full,0))
        if kind == :full && !full_kernel_checked(kx,ky)
            println("$kx,$ky full skipped because the quartic kernel is unverified")
            continue
        end
        r = solve_dictionary(M,kind;optimizer=opt,shell)
        @printf "%d,%d %9s %2d  %.10f %-15s %4d %5d %7d %7.2f %7.2f\n" kx ky kind shell r.L r.status r.nV r.block r.rows r.build r.solve
        flush(stdout)
    end
end
@printf "Peak process RSS %.2f GiB\n" Sys.maxrss()/2^30
