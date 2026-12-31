"""R390. Finite isolated maximum-response ray measurements in rectified pixels.

Standard library only. Coordinates are in pixels relative to the principal point.
Input errors are intervals, not standard deviations. See the R390 proofs for
visibility, the conditional horizontal block, and what a witness certifies.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import ceil, floor, isqrt
from typing import NamedTuple


def rat(x):
    if isinstance(x, (float, bool)):
        raise TypeError("use integers, fractions or explicit decimal strings")
    return F(x)


def _band(x):
    if not isinstance(x, (tuple, list)):
        x = (x, x)
    a, b = map(rat, x)
    if a > b:
        raise ValueError("inverted interval")
    return a, b


def _minus(a, b):
    return a[0]-b[1], a[1]-b[0]


def _mul(a, b):
    v = [x*y for x in a for y in b]
    return min(v), max(v)


def _sq(a):
    return (F(0) if a[0] <= 0 <= a[1] else min(x*x for x in a),
            max(x*x for x in a))


def _inv(a):
    if a[0] <= 0:
        raise ValueError("strictly positive denominator required")
    return 1/a[1], 1/a[0]


def _atanh(z, n=23):
    # 0 <= z <= 1/3. Return brackets for 2 atanh(z).
    h = z*z
    v = sum(z*h**i/(2*i+1) for i in range(n))
    return 2*v, 2*(v+z*h**n/((2*n+1)*(1-h)))


_LOG2 = _atanh(F(1, 3))


@lru_cache(maxsize=2048)
def neglog2(x):
    """Enclose -2 ln x for rational 0 < x <= 1. The 2 is a factor."""
    v = rat(x)
    if not 0 < v <= 1:
        raise ValueError("invalid normalized intensity")
    m = v.denominator.bit_length()-v.numerator.bit_length()
    if v*(1 << m) > 1:
        m -= 1
    y = v*(1 << m)
    a, b = _atanh((1-y)/(1+y))
    grid = 1 << 64
    return (F(floor(2*(a+m*_LOG2[0])*grid), grid),
            F(ceil(2*(b+m*_LOG2[1])*grid), grid))


def transform(readings, offset=0, *, inner=False):
    """(eye,s,Ilo,Ihi) to g bounds, with observed intensity = profile + offset.

    Offset as a band gives an outer relaxation of a common offset. Inner bands
    contract both ends strictly for witnesses. Bins touching 0 or 1 are rejected.
    """
    out = []
    pad = F(1, 1 << 64) if inner else 0
    d = _band(offset)
    if inner and d[0] != d[1]:
        raise ValueError("inner bounds require a fixed offset")
    for eye, s, l, h in readings:
        a, b = _minus(_band((l, h)), d)
        if not 0 < a <= b < 1:
            raise ValueError("requires unsaturated bins strictly inside (0,1)")
        low, high = neglog2(b)[int(inner)]+pad, neglog2(a)[int(not inner)]-pad
        if low <= 0 or high < low:
            raise ValueError("unresolved or empty log interval")
        out.append((eye, rat(s), low, high))
    return tuple(out)


def _clip(poly, c):
    """Intersect a rational convex polygon with c0 + c1*p + c2*y >= 0."""
    out = []
    x = poly[-1]
    u = c[0]+c[1]*x[0]+c[2]*x[1]
    for z in poly:
        v = c[0]+c[1]*z[0]+c[2]*z[1]
        if u*v < 0:
            t = u/(u-v)
            out.append(tuple(a+t*(b-a) for a, b in zip(x, z)))
        if v >= 0:
            out.append(z)
        x, u = z, v
    return list(dict.fromkeys(out))


def _span(poly):
    # Return the extrema of signed squared correlation on the full polygon.
    samples = set(poly)
    for (p, y), (q, z) in zip(poly, poly[1:]+poly[:1]):
        a, b = q-p, z-y
        if a*b:
            t = (b*p-2*a*y)/(a*b)
            if 0 < t < 1:
                samples.add((p+t*a, y+t*b))
    vals = [(p*abs(p)/y, p, y) for p, y in sorted(samples)]
    return min(vals), max(vals)


def _diff(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _linear(c, p, y):
    return c[0]+c[1]*p+c[2]*y


class Sector(NamedTuple):
    low: F                # signed square, i.e. rho*abs(rho)
    high: F
    polygon: tuple        # BEFORE SPD clipping
    block: tuple | None   # rational (A,K,Ar), only when centres are fixed
    low_block: tuple | None
    high_block: tuple | None


def regions(rows, left, right, fb, near, far):
    """Feasible signed squared correlations, as up to two sign sectors.

    rows is (eye, absolute horizontal pixel s, g_lo, g_hi), eye 0=L,1=R.
    Use ONLY for certified in-range maxima on the peak row. fb=fx*baseline.
    With exact centres the endpoints are sharp for closed g intervals. With
    horizontal centre intervals this is an outer enclosure only. Empty tuple
    means incompatible; insufficient input raises. Endpoints ±1 are open.
    """
    centers = _band(left), _band(right)
    known = all(x == y for x, y in centers)
    fb, near, far = map(rat, (fb, near, far))
    d = _minus(*centers)
    if not (d[0] > 0 and fb > 0 and 0 < near < far):
        raise ValueError("positive separated centres and depth bounds required")
    tmin, tmax = _mul(_band(near/fb), d), _mul(_band(far/fb), d)
    if tmin[0] > 1 or tmax[1] < 1:
        return ()
    items, points = [], []
    amin = [F(0), F(0)]
    for eye, pixel, l, h in rows:
        if eye not in (0, 1):
            raise ValueError("eye must be 0 or 1")
        lo, hi = _band((l, h))
        s = _band(rat(pixel))  # The sensor knot itself must be fixed.
        r = [_minus(s, x) for x in centers]
        L, H = _sq(r[eye])
        if L == 0 or lo <= 0:
            raise ValueError("unresolved peak offset or unbounded transformed error")
        # w = (u,v), P = w^T C w. Clip extrema supply lower bounds on A, Ar.
        amin[eye] = max(amin[eye], tmin[0]**2*L/hi)
        points.append((s[0], H/lo))
        u = _mul(r[1], _inv(d))
        v = _mul(_minus(centers[0], s), _inv(d))
        W = (_sq(u), _mul(_band(2), _mul(u, v)), _sq(v))
        N = (u, v, _band(0)) if eye == 0 else (_band(0), u, v)
        items.append((W, N, lo/H, hi/L))
    if not all(amin) or len(set(x for x, _ in points)) < 2:
        raise ValueError("at least one sample per eye, two distinct arguments required")

    # Endpoint variance bounded by two-point interpolation and Cauchy-Schwarz.
    def cap(center):
        return min(2*(_sq(_minus(_band(x), center))[1]*b +
                      _sq(_minus(_band(y), center))[1]*a)/(x-y)**2
                   for (x, a), (y, b) in combinations(points, 2) if x != y)

    ml, mr = map(cap, centers)
    if ml < amin[0] or mr < amin[1]:
        return ()
    yl, yh = amin[1]/ml, mr/amin[0]
    lim = F(isqrt(ceil(yh))+1)
    output = []
    for sign in (-1, 1):
        pl, ph = (-lim, 0) if sign == -1 else (0, lim)
        poly = [(F(pl), yl), (F(ph), yl), (F(ph), yh), (F(pl), yh)]
        lower, upper = [(1/ml, F(0), F(0))], [(1/amin[0], F(0), F(0))]
        tests = []
        # On a sign sector, choose the favorable end of every uncertain coefficient.
        j = int(sign > 0)

        def upper_form(vector):
            return vector[0][1], vector[1][j], vector[2][1]

        def lower_form(vector):
            return vector[0][0], vector[1][1-j], vector[2][0]

        for W, N, l, h in items:
            lower.append(lower_form([_mul(w, _band(l)) for w in W]))
            upper.append(upper_form([_mul(w, _band(h)) for w in W]))
            tests.append(_diff(upper_form(N), lower_form([_mul(w, tmin) for w in W])))
            tests.append(_diff(upper_form([_mul(w, tmax) for w in W]), lower_form(N)))
        tests.extend(_diff(u, l) for l in lower for u in upper)
        for c in tests:
            poly = _clip(poly, c)
            if not poly:
                break
        if not poly:
            continue
        lo, hi = _span(poly)
        if lo[0] >= 1 or hi[0] <= -1:
            continue

        def witness(candidate):
            val, p, y = candidate
            if not known or abs(val) >= 1:
                return None
            l = max(_linear(c, p, y) for c in lower)
            u = min(_linear(c, p, y) for c in upper)
            if not 0 < l <= u:
                raise ArithmeticError("inconsistent scale projection")
            A = 2/(l+u)
            return A, A*p, A*y

        x = sum(z[0] for z in poly)/len(poly)
        y = sum(z[1] for z in poly)/len(poly)
        mid = witness((x*abs(x)/y, x, y))
        output.append(Sector(max(lo[0], F(-1)), min(hi[0], F(1)), tuple(poly),
                             mid or witness(lo if sign > 0 else hi), witness(lo), witness(hi)))
    return tuple(output)


def lift(block, left, right, fx, fy, baseline, *, row=0, vertical=1, shears=(0, 0)):
    """Complete conditioned (L,R) covariance by externally specified vertical moments.

    Coordinates relative to principal point, positive horizontal baseline.
    Returns camera centre coordinates of the Gaussian in metres and its SPD covariance.
    """
    l, r, fx, fy, B, v, V, p, q = map(rat, (left, right, fx, fy, baseline, row,
                                           vertical, *shears))
    a, k, b = map(rat, block)
    if min(l-r, fx, fy, B, V, a) <= 0 or a*b <= k*k:
        raise ValueError("invalid geometry or nonpositive block")
    d = l-r
    Z = fx*B/d
    # Columns of inverse map: deltaZ=Z*(R-L)/d, deltaX=Z*L/fx+l*deltaZ/fx
    x = (Z*(1-l/d)/fx, -Z*v/(fy*d), -Z/d)
    y = (Z*l/(fx*d), Z*v/(fy*d), Z/d)
    z = tuple(p*h+q*j+t for h, j, t in zip(x, y, (0, Z/fy, 0)))
    S = tuple(tuple(a*x[i]*x[j]+k*(x[i]*y[j]+y[i]*x[j])+b*y[i]*y[j]+V*z[i]*z[j]
                    for j in range(3)) for i in range(3))
    return (Z*l/fx, Z*v/fy, Z), S


def circuits(rows):
    """Quadratic compatibility filters from all pairs at repeated s and 4-tuples.

    Each emitted pair of quadratics must have nonnegative sum at (left,right).
    Only for rows of strictly positive untruncated point measurements.
    """
    data = [(e, rat(s), rat(a), rat(b)) for e, s, a, b in rows]
    if any(e not in (0, 1) or not 0 < a <= b for e, _, a, b in data):
        raise ValueError("invalid measurement")
    checks = []
    for size in (2, 4):
        for sample in combinations(data, size):
            xs = [s for _, s, _, _ in sample]
            if len(set(xs)) != (1 if size == 2 else 4):
                continue
            weights = [F(1), F(-1)] if size == 2 else [
                1/((x-xs[(i+1)%4])*(x-xs[(i+2)%4])*(x-xs[(i+3)%4]))
                for i, x in enumerate(xs)]
            for sign in (1, -1):
                terms = [[F(0)]*3 for _ in (0, 1)]
                for (eye, s, lo, hi), w in zip(sample, weights):
                    f = sign*w/(lo if sign*w > 0 else hi)
                    terms[eye][0] += f*s*s
                    terms[eye][1] -= 2*f*s
                    terms[eye][2] += f
                checks.append(tuple(map(tuple, terms)))
    return tuple(checks)


def survives(checks, left, right):
    """False safely excludes a horizontal peak rectangle. True requires more checks."""
    def maximum(q, z):
        c, b, a = q
        l, u = z
        if a < 0 and l < -b/(2*a) < u:
            return c-b*b/(4*a)
        return c+max(l*(b+l*a), u*(b+u*a))
    l, r = _band(left), _band(right)
    return all(maximum(p, l)+maximum(q, r) >= 0 for p, q in checks)


def interior(rows, left, right, fb, near, far):
    """Sufficient test excluding both endpoints of every measured ray segment.

    Returns True only when each possible endpoint contradicts at least one
    measurement via a centre-to-endpoint chord. Requires same central row and
    centre inside the axial clipping interval. Does NOT establish feasibility.
    """
    centers = _band(left), _band(right)
    d = _minus(*centers)
    fb, near, far = map(rat, (fb, near, far))
    if not (d[0] > 0 and fb > 0 and 0 < near < far):
        raise ValueError("invalid geometry")
    if near*d[1] > fb or far*d[0] < fb:
        return False
    data = [(eye, rat(s), rat(lo), rat(hi)) for eye, s, lo, hi in rows]
    if not data or any(e not in (0, 1) or not 0 <= a <= b for e, _, a, b in data):
        raise ValueError("invalid measurements")

    def excluded(e, s, upper, z):
        for k, y, lower, _ in data:
            # For the target, t=y-x_k. The fractional distance along the
            # chord is 1/(1+d*((s-y)*z/fb+e-k)/t).
            a, b = _minus(_band(y), centers[k])
            c = (s-y)*z/fb+e-k
            if (a > 0 and c > 0) or (b < 0 and c < 0):
                ratio = d[0]*abs(c)/max(abs(a), abs(b))
                if lower*(1+ratio)**2 > upper:
                    return True
        return False

    return all(excluded(e, s, high, z) for e, s, _, high in data for z in (near, far))


def certified(rows, left, right, fb, near, far):
    """Run chord checks before conditional inversion. Inconclusive raises."""
    rows = tuple(rows)
    if not interior(rows, left, right, fb, near, far):
        raise ValueError("possible endpoint: no unconditional certificate")
    return regions(rows, left, right, fb, near, far)


class Thickness(NamedTuple):
    infimum: F                 # variance in m^2, zero is open
    sup_lower: F
    sup_upper: F
    min_block: tuple | None
    near_max_block: tuple      # witnesses at least sup_lower


def _cells(hull, forms, largest):
    for c in forms:
        poly = list(hull)
        for other in forms:
            if c != other:
                poly = _clip(poly, _diff(c, other) if largest else _diff(other, c))
                if not poly:
                    break
        if poly:
            yield c, poly


def _threshold(cells, q):
    # Maximize y-p^2-q*lambda on a piecewise affine lower scale envelope.
    best = None
    for c, poly in cells:
        _, b, a = c
        for (p, y), (r, z) in zip(poly, poly[1:]+poly[:1]):
            dp, dy = r-p, z-y
            t = F(0)
            if dp:
                t = (dy-2*p*dp-q*(b*dp+a*dy))/(2*dp*dp)
                t = min(F(1), max(F(0), t))
            elif dy*(1-q*a) > 0:
                t = F(1)
            x, v = p+t*dp, y+t*dy
            s = _linear(c, x, v)
            item = (v-x*x-q*s, x, v, s)
            if best is None or item > best:
                best = item
    if best is None:
        raise ArithmeticError("no scale envelope")
    return best


def thickness(rows, left, right, fb, near, far, *, bits=44):
    """Variance of axial depth given L,V for fixed centres. Returns None on
    inconsistency. Requires the chord test. bits is a bisection count.
    """
    if type(bits) is not int or bits < 1:
        raise ValueError("positive bisection count required")
    rows = tuple(rows)
    l, r = rat(left), rat(right)
    sectors = certified(rows, l, r, fb, near, far)
    if not sectors:
        return None
    d = l-r
    factor = (rat(fb)/d**2)**2
    lower, upper = [], []
    for e, s, g, h in rows:
        s = rat(s)
        u, v = (s-r)/d, (l-s)/d
        for out, a in ((lower, g), (upper, h)):
            f = rat(a)/(s-(l, r)[e])**2
            out.append((f*u*u, 2*f*u*v, f*v*v))

    inf, arg = None, None
    cells = []
    for sector in sectors:
        for c, poly in _cells(sector.polygon, upper, False):
            for p, y in poly:
                s = _linear(c, p, y)
                value = max(F(0), (y-p*p)/s)
                if inf is None or value < inf:
                    inf = value
                    arg = (1/s, p/s, y/s) if inf else None
        cells.extend(_cells(sector.polygon, lower, True))
    # y/lambda is bounded above by the largest vertex ratio.
    top = max(y/_linear(c, p, y) for c, poly in cells for p, y in poly)
    low = F(0)
    margin, x, v, s = _threshold(cells, low)
    if margin <= 0 or inf is None:
        raise ArithmeticError("no positive thickness witness")
    for _ in range(bits):
        mid = (low+top)/2
        gap, xx, vv, ss = _threshold(cells, mid)
        if gap >= 0:
            low, x, v, s = mid, xx, vv, ss
        else:
            top = mid
    low = (v-x*x)/s
    return Thickness(factor*inf, factor*low, factor*top, arg, (1/s, x/s, v/s))
