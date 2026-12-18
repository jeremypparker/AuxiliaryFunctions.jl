
# Trace-threshold Lyapunov bounds in the original linear fibre.
_trace_product(A, B) = [sum(A[i, l] * B[l, j] for l in axes(A, 2))
                        for i in axes(A, 1), j in axes(B, 2)]
_trace_form(M, w) = sum((i == j ? 1 : 2) * (w[i] * w[j]) * M[i, j]
                        for i in eachindex(w) for j in i:length(w))
_trace_pair(A, B) = sum(A[i, j] * B[j, i] for i in axes(A, 1), j in axes(A, 2))

function _trace_matrix!(m, name, n, ansatz)
    refs = Dict((i, j) => auxfunction!(m, Symbol(name, "_", i, "_", j), ansatz)
                for i in 1:n for j in i:n)
    return [refs[min(i, j), max(i, j)] for i in 1:n, j in 1:n]
end

_trace_known(v::AuxFunctionRef, bits) =
    polynomial((_dyadic(c, bits), idx) for (idx, c) in coefficients(JuMP.value(v)))

"""
    trace_threshold_bound(setup, k, metric; optimizer, reference = metric,
                          metric_ansatz = nothing, frozen = nothing, ...)

Solve one block of a trace-threshold search on a compact invariant base. In a
fresh model, setup declares a linear fibre and returns (w, Z, tau, on) with
scalar ansatze Z and tau. Optional fields are v (scalar coboundary ansatz),
scalar_on, metric_on and Z_on (default on), and xdegree, scalar_xdegree,
metric_xdegree and Z_xdegree (base degrees of the certificates). Domains must
contain the corresponding projection of the invariant base.

For metric P and S = (Lie_f P + A'P + PA)/2 the tests are Z >= 0,
P Z R + R Z P - R Z R >= S - tau P and
bound >= k*tau + tr(P Z) + Lie_f v. The fixed symmetric reference R gives
a lower bound on P Z P, since their difference is (P-R) Z (P-R).
Thus Y0 = P Z P satisfies the trace-threshold inequalities, and its
normalized trace is tr(P Z). R = P gives the exact change of variables for
a constant metric. A constant reference also limits the degree for polynomial P.

By default P is fixed. To update it, pass a scalar metric_ansatz and
frozen = (Z = previous.Z, tau = previous.tau). This step rechecks positivity
of the frozen, rounded Z and certifies P >= metric_floor*I. For a fixed
nonconstant metric the same positivity certificate is imposed. The returned
metric, Z and tau use dyadic coefficients for the next SDP. The bound and
checks refer to the solved model before rounding its decisions. A finite
certificate meeting residual_tol and eig_tol can be accepted even when the
solver reports slow progress or a time limit. Pass target to test feasibility at a fixed bound.
"""
function trace_threshold_bound(setup::Function, k::Integer, metric::AbstractMatrix;
        optimizer, reference = metric, metric_ansatz = nothing, frozen = nothing,
        metric_floor::Real = 1//100, metric_ceiling = nothing, bits::Int = 20,
        target = nothing, residual_tol::Real = 1e-6, eig_tol::Real = 1e-7, configure = m -> nothing)
    m = AuxModel(optimizer)
    JuMP.set_silent(m)
    configure(m)
    spec = setup(m)
    w = spec.w
    n = length(w)
    1 <= k <= n || throw(ArgumentError("k must be between 1 and the fibre dimension"))
    w.spec.projective && throw(ArgumentError("trace threshold needs a linear fibre"))
    metric_floor > 0 || throw(ArgumentError("metric_floor must be positive"))
    updating = metric_ansatz !== nothing
    updating == (frozen !== nothing) || throw(ArgumentError("supply both metric_ansatz and frozen to update the metric"))
    for M in (metric, reference)
        size(M) == (n, n) && all(M[i, j] == M[j, i] for i in 1:n for j in i:n) || throw(ArgumentError("expected a symmetric $n by $n matrix"))
    end
    R = KnownPoly.(reference)
    P = updating ? _trace_matrix!(m, :P, n, metric_ansatz) : KnownPoly.(metric)
    Z = updating ? frozen.Z : _trace_matrix!(m, :Z, n, spec.Z)
    tau = updating ? frozen.tau : auxfunction!(m, :tau, spec.tau)
    v = get(spec, :v, nothing)
    coboundary = v === nothing ? 0 : Lie(auxfunction!(m, :v, v))
    _ensure_free_homogeneous!(m)
    form(M) = _trace_form(M, w)
    qw = KnownPoly(q(w))
    D = get(spec, :xdegree, nothing)
    Dm = get(spec, :metric_xdegree, D)
    Ds = get(spec, :scalar_xdegree, D)
    if updating || any(p -> degree(p) > 0, P)
        mon = get(spec, :metric_on, spec.on)
        condition!(m, form(P) + AuxAffine() - metric_floor * qw >= 0; on = mon, name = "metric",
                   degree = Dm === nothing ? nothing : Dm + 2)
        if metric_ceiling !== nothing
            condition!(m, metric_ceiling * qw - form(P) + AuxAffine() >= 0; on = mon, name = "cap",
                       degree = Dm === nothing ? nothing : Dm + 2)
        end
    else
        constants = [get(p.p.terms, mono(KMono), zero(QQ)) for p in P]
        isposdef(Symmetric(Float64.(constants))) || throw(ArgumentError("metric must be positive definite"))
    end
    L = _trace_product(_trace_product(P, Z), R)
    RZR = _trace_product(_trace_product(R, Z), R)
    matrix_degree = D === nothing ? nothing : D + 2
    zon = get(spec, :Z_on, spec.on)
    zd = get(spec, :Z_xdegree, D)
    condition!(m, form(Z) + AuxAffine() >= 0; on = zon, name = "majoriser",
               degree = zd === nothing ? nothing : zd + 2)
    threshold = form(L + permutedims(L) - RZR) - Lie(form(P)) / 2 + tau * form(P)
    condition!(m, threshold >= 0; on = spec.on, name = "threshold", degree = matrix_degree)
    bound = JuMP.@variable(m, base_name = "bound")
    condition!(m, bound - k * tau - _trace_pair(P, Z) - coboundary >= 0;
               on = get(spec, :scalar_on, spec.on), name = "trace", degree = Ds)
    if target === nothing
        JuMP.@objective(m, Min, bound)
    else
        JuMP.fix(bound, target)
    end
    JuMP.optimize!(m)
    status = JuMP.termination_status(m)
    check = JuMP.has_values(m) ? certificate_check(m) : NamedTuple[]
    # A feasible upper certificate does not require objective optimality.
    solved = status in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL, MOI.SLOW_PROGRESS, MOI.TIME_LIMIT) &&
             !isempty(check) && isfinite(JuMP.value(bound)) &&
             all(c -> c.max_residual <= residual_tol && c.min_eig >= -eig_tol, check)
    return (solved = solved, status = status, bound = solved ? JuMP.value(bound) : NaN,
            metric = solved && updating ? map(p -> _trace_known(p, bits), P) : metric,
            Z = solved && !updating ? map(z -> _trace_known(z, bits), Z) : updating ? Z : nothing,
            tau = solved && !updating ? _trace_known(tau, bits) : updating ? tau : nothing,
            model = m, check = check)
end
