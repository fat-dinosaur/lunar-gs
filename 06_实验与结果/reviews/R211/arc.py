"""Global support bounds for R204's particular original images. See PROOF.md."""
from model import (I, D, R, EPS, D1, D2, V3, K, HMAX, LOCK, DIRECTION, LINEAR, QUAD, OLD, G,
                   n, add, sub, mul, norm, dot, unit, high, low, absolute, largest,
                   factors, light, photo, flat)


def vecdiv(x, a):
    return mul(1/a, x)


def gradient(pair, m):
    b, w = pair
    return sub(vecdiv(b, 1+dot(b, m)), vecdiv(w, 1+dot(w, m)))


def hessian(pair):
    return sum((norm(x)/(1-R*norm(x)))**2 for x in pair)


def direction(third, j, sign):
    # Only a test direction. Recenter after each update, then renormalize rigorously.
    u = LINEAR[j]
    for _ in range(12):
        m = mul(R, unit(u))
        delta = sub(gradient(third, m), gradient(OLD[j], m))
        u = tuple(low(sign*z) for z in add(delta, LINEAR[j]))
    return unit(u)


def psi(third, j, m):
    return photo(third, m)-photo(OLD[j], m)+dot(LINEAR[j], m)


def maximum(third, j, sign):
    u = direction(third, j, sign)
    m0 = mul(R, u)
    g = mul(sign, add(sub(gradient(third, m0), gradient(OLD[j], m0)), LINEAR[j]))
    radial = dot(u, g)
    transverse = g[1]*u[0]-g[0]*u[1]
    curvature = radial/R-hessian(third)-hessian(OLD[j])
    assert curvature.lo > 0 and radial.lo > 0
    a, b = R*radial/2, sign*4*QUAD[j]
    delta = b*n(-1).exp()/a
    upper = sign*psi(third, j, m0)+transverse**2/(2*curvature)+a*(delta.exp()-1)
    # An actual surface point shifted radially to compensate the z^2 remainder.
    r = (1-delta).sqrt()
    point = mul(32*r, u)
    z = 2*((delta-1)/2).exp()
    m = mul(z/1024, point)
    assert norm(point).hi < 33*D
    lower = sign*(psi(third, j, m)+QUAD[j]*z*z)
    assert lower.lo <= upper.hi
    return I(lower.lo, upper.hi)


def extrema(h):
    third = factors(light(h), V3)
    M, negm = (largest(*(maximum(third, j, sign) for j in range(2))) for sign in (1, -1))
    lo, hi = flat(h)
    # lambda = log(g_flat/g_hill). Old and third errors are each bounded by EPS.
    lower = M-3*EPS-hi
    upper = -negm+3*EPS-lo
    span = upper-lower
    return dict(h=h, M=M, m=-negm, gain_lo=lower, gain_hi=upper, slack=span)


def slope_ratio(h):
    # Absolute oscillation bound for the derivative of log LS over the slope ball,
    # multiplied by D3. A value below 1 gives strict monotonicity off the lock band.
    t = light(h)
    b, w = factors(t, V3)
    sp = ((h+K*t[1])/(-t[0]), K)
    bp = vecdiv(sub(sp, b), h)
    wp = vecdiv(sub(sp, w), h+V3[2])
    beta, omega = R*norm(b), R*norm(w)
    bound = (2*R*norm(sub(bp, wp))/(1-beta**2)
             +2*R*R*norm(wp)*norm(sub(w, b))/((1-beta)*(1-omega)))
    return bound*(h+V3[2])


def monotone():
    a, b = n(".35"), n(".54")
    count = 256
    bounds, speeds, curvatures = [], [], []
    for j in range(count):
        step = (b-a)/count
        h = I((a+j*step).lo, (a+(j+1)*step).hi)
        bounds.append(slope_ratio(h))
        third = factors(light(h), V3)
        for k, old in enumerate(OLD):
            speeds.append(norm(add(sub(sub(*third), sub(*old)), LINEAR[k])).lo)
            curvatures.append((hessian(third)+hessian(old)).hi)
    top = high(largest(*bounds)).bound(0, ".99")
    # The largest and smallest values occur where all three cameras are in the field.
    speed = I(min(speeds), min(speeds)).bound(".9", "1.5")
    curvature = I(max(curvatures), max(curvatures)).bound(0, 15)
    outer = (63*(-n(63**2)/2048).exp()/512).bound(0, ".018")
    margin = ((R-outer)*speed-curvature*(R*R+outer*outer)/2
              -8*largest(*QUAD)).bound(".001", ".1")
    # Entire middle band D1 <= D3 <= D2. Use two fixed physical points.
    h = I((D1-V3[2]).lo, (D2-V3[2]).hi)
    third = factors(light(h), V3)
    m = (-R, n(0))
    sep = (psi(third, 1, m)-psi(third, 0, mul(-1, m))
           +4*n(-1).exp()*(QUAD[1]-QUAD[0])).bound(".09", ".11")
    return dict(derivative_cells=n(count), derivative_ratio=top, central_separation=sep,
                min_speed=speed, hessian=curvature, field_margin=margin)


def upper_tail():
    # For h >= .54, the quadratic Taylor remainder on the full slope ball suffices.
    a, b = n(".54"), HMAX
    count = 32
    gaps = []
    for i in range(count):
        step = (b-a)/count
        h = I((a+i*step).lo, (a+(i+1)*step).hi)
        third = factors(light(h), V3)
        maxabs = largest(*(R*norm(add(sub(sub(*third), sub(*OLD[j])), LINEAR[j]))
                           +R*R*(hessian(third)+hessian(OLD[j]))/2+4*absolute(QUAD[j])
                           for j in range(2)))
        lo, hi = flat(h)
        gaps.append(hi-lo+6*EPS-2*maxabs)
    margin = I(min(x.lo for x in gaps), min(x.hi for x in gaps))
    return dict(cells=n(count), min_slack_bound=margin.bound(".001", ".2"))


def low_witness(row):
    # Explicit globally smooth allocation with both flat coefficients strictly positive.
    mu, tau = n("-.0037"), n(".084")
    u, v = n(".0092"), n(".056")
    lo, hi = flat(n(".35"))
    mid = (lo+hi)/2
    xi = largest(absolute(row["M"]-mu), absolute(row["m"]-mu))/tau
    xi.bound(0, ".997")
    assert (v*xi).hi < ((hi-lo)/2).lo
    c = ((mu-mid).exp()).bound("1.046", "1.047")
    third = ((tau-u-v)*xi).bound(0, ".0188")
    wmin = ((mid-v*xi).exp()-lo.exp())/(hi.exp()-lo.exp())
    wmax = ((mid+v*xi).exp()-lo.exp())/(hi.exp()-lo.exp())
    assert wmin.lo > 0 and wmax.hi < D
    F64 = (sum(absolute(x)*64 for x in G)**2)/(-2048*dot(G, DIRECTION))
    plane = (D1*(F64+2*EPS).exp()).bound(1, "5.524")
    d3 = V3[2]+n(".35")
    need = ((row["M"]-row["m"]-8*EPS).exp()-1)*d3/(D1-d3)
    need.bound(".88", ".90")
    # Brightness share of the Lambert contribution in the first raw image.
    def fraction(weight):
        L = (1-weight)*(-EPS).exp()
        return L/(L+weight*EPS.exp())
    return dict(flat_gain=c, log_gain=mu-mid, xi_abs=xi, hill_old=u*xi+n(".000357"),
                min_osc_required=need, share_L1_floor=fraction(wmax), share_L1_ceil=fraction(wmin),
                third_distance=third, share_low=wmin, share_high=wmax, plane_ratio=plane)


def run():
    rows = {"low": extrema(n(".35")), "lock": extrema(LOCK)}
    rows["example"] = low_witness(rows["low"])
    rows["pure"] = {key+"_critical": (row["M"]-row["m"])/8
                    for key, row in rows.items() if key in ("lock", "low")}
    rows["central"] = monotone()
    rows["tail"] = upper_tail()
    for name, bounds, sign in (("first", (".41690953", ".41690955"), 1),
                               ("second", (".50775768", ".50775770"), -1)):
        for i, x in enumerate(bounds):
            row = extrema(n(x))
            assert (row["slack"]*(1-2*i)*sign).lo > 0, row
            rows[name+str(i)] = row
    return rows


if __name__ == "__main__":
    for name, row in run().items():
        print(name, row)
