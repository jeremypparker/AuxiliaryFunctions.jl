# With c = cos(theta), the mean and energy stationarity conditions on the
# one-mode state give m = 1/(8d) and sum of the two mode powers m-m^2.
function plane_wave(c)
    d = (1-c)*(1+2c)
    m = 1/(8d)
    (; m, value = 128*(1-c)*m*(1-m))
end

# aE + b*z0. Its residual is a*(z0-centre)^2 plus a quadratic
# Fourier symbol with a double zero at c, when U = upper.
function quadratic_tangent(c)
    b = -1/(4*(1-4c))
    d = (1-c)*(1+2c)
    a = 2*(1-c)-8b*d
    (; a,b,centre = (a-b)/(2a), upper = 16*(a+b)^2/a)
end

"Rational brackets and identity checks for the uniform obstruction and comparison bound."
function uniform_checks()
    lo, hi = Q(-414295,1000000), Q(-414294,1000000)
    c = Q(-4142947,10000000)
    wave = plane_wave(c)
    quad = quadratic_tangent(c)
    # The same brackets imply d>1/8, a>0, b<0, and a positive wave power
    # at a crossing by continuity.
    for t in (lo,hi,c)
        @assert 0 < plane_wave(t).m < 1
        a,b = quadratic_tangent(t).a,quadratic_tangent(t).b
        @assert a > 0 && b < 0
        # Both sides are quadratic in s. The equality at three values is exact.
        for s in (-1,0,1)
            @assert a + 8b*(1-s)*(1+2s) - 2*(1-s) == -16b*(s-t)^2
        end
    end
    @assert plane_wave(lo).m > quadratic_tangent(lo).centre
    @assert plane_wave(hi).m < quadratic_tangent(hi).centre
    @assert quad.upper - wave.value == 64quad.a*(wave.m-quad.centre)^2
    @assert Q(4521324404,100000000) < wave.value <= quad.upper < Q(4521324405,100000000)
    (; cosine = c, lower = wave.value, upper = quad.upper, safe_upper = Q(4521324405,100000000))
end
