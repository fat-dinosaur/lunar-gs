"""R239: scalar bounded-error estimation. No datasets, random draws or external LP solver."""
from fractions import Fraction as Q
from itertools import combinations, product
from math import isqrt
from audit import demand, record, vec


def merge(parts):
    result = []
    for a, b in sorted(parts):
        if not result or a > result[-1][1]:
            result.append((a, b))
        else:
            result[-1] = result[-1][0], max(b, result[-1][1])
    return result


def cut(interval, slope, intercept):
    """Intersect a bounded interval with slope*d <= intercept."""
    if interval is None:
        return None
    l, h = interval
    if slope > 0:
        h = min(h, Q(intercept, slope))
    elif slope < 0:
        l = max(l, Q(intercept, slope))
    elif intercept < 0:
        return None
    return (l, h) if l <= h else None


def offsets(g, y, rho, k, D):
    """Exact feasibility for y_i = g_i*d + b + e_i, dropping up to k rows."""
    parts = []
    for rows in combinations(range(len(g)), len(g)-k):
        piece = (-D, D)
        for i, j in combinations(rows, 2):
            p, q = g[i]-g[j], y[i]-y[j]
            piece = cut(piece, p, q+rho[i]+rho[j])
            piece = cut(piece, -p, -q+rho[i]+rho[j])
            if piece is None:
                break
        if piece is not None:
            parts.append(piece)
    return merge(parts)


def overlap(g, y, rho, k, D):
    """Alternative scan: all changes of relative order of offset endpoints."""
    edges = [(y[i]+s*rho[i], -g[i]) for i in range(len(g)) for s in (-1, 1)]
    nodes = {-D, D}
    for (a, b), (c, d) in combinations(edges, 2):
        if b != d:
            x = (c-a)/(b-d)
            if -D <= x <= D:
                nodes.add(x)

    def good(x):
        intervals = [(t-s*x-r, t-s*x+r) for t, s, r in zip(y, g, rho, strict=True)]
        return any(sum(l <= z <= h for l, h in intervals) >= len(g)-k
                   for z, _ in intervals)
    t = sorted(nodes)
    spans = [(a, b) for a, b in zip(t, t[1:]) if good((a+b)/2)]
    return merge(spans+[(a, a) for a in nodes if good(a)])


def protected(l, h, r, tau2):
    """Witness inside [h-r,l+r] closest to zero, with exact square comparisons."""
    if h-r > l+r:
        return None
    a = max(h-r, min(l+r, Q(0)))
    if any((a-x)**2 > x*x+tau2 for x in (l, h)):
        return None
    return a


def exact_root(n):
    v = Q(isqrt(n.numerator), isqrt(n.denominator))
    demand(v*v == n, "test cases must have rational roots", n)
    return v


def curve(D, tau, radius):
    width = 2*min(D, radius)
    return max(width/2, width-exact_root(max(Q(0), width-D)**2+tau**2))


def fixed():
    g = vec(-2, -1, 0, 1, 2)
    rho = (Q(1, 2),)*5
    # Cross-check the radius from all common supports vs. consecutive sorted blocks.
    radii = []
    for k in range(3):
        m = 5-2*k
        span = min(max(t)-min(t) for t in combinations(g, m))
        demand(span == min(g[i+m-1]-g[i] for i in range(6-m)))
        radii.append(1/span if span else "unbounded")
    demand(radii == [Q(1, 4), Q(1, 2), "unbounded"])
    radius = radii[1]
    examples = {
        "zero_or_one": vec(0, Q(-1, 2), 0, Q(1, 2), 2),
        "opposite_signs": vec(Q(3, 2), 0, 0, 0, Q(3, 2)),
        "slack": g,
        "contradiction": vec(-20, 20, -20, 20, -20),
    }
    pieces = {}
    for name, y in examples.items():
        pieces[name] = offsets(g, y, rho, 1, Q(2))
        demand(pieces[name] == overlap(g, y, rho, 1, Q(2)), name)
    demand(pieces["zero_or_one"][0][0] == 0 and pieces["zero_or_one"][-1][-1] == 1)
    demand(pieces["opposite_signs"] == [(Q(-1, 2),)*2, (Q(1, 2),)*2])
    demand(pieces["slack"] == [(Q(2, 3), Q(4, 3))] and not pieces["contradiction"])
    parameters = [(Q(2), t) for t in vec(0, Q(1, 4), Q(1, 2), 1)]
    parameters += [(Q(3, 4), Q(1, 3)), (Q(3, 4), Q(0)), (Q(1, 4), Q(0))]
    checks = {}
    for D, tau in parameters:
        R = curve(D, tau, radius)
        width = 2*min(D, radius)
        lo = min(Q(0), D-width)
        hi = lo+width
        # A common data vector for the two endpoint truths, on different valid rows.
        y = tuple(s*(lo if i == 0 else hi if i == 4 else (hi+lo)/2) for i, s in enumerate(g))
        actual = offsets(g, y, rho, 1, D)
        demand(actual == overlap(g, y, rho, 1, D))
        demand(actual[0][0] == lo and actual[-1][1] == hi, "pair", D, tau)
        a = protected(lo, hi, R, tau*tau)
        demand(a is not None and max(abs(a-lo), abs(a-hi)) == R)
        demand(2*R == width or (hi-R-lo)**2 == lo**2+tau**2, "tight", D, tau)
        demand(protected(lo, hi, R-Q(1, 10000), tau*tau) is None)
        checks[f"D={D},tau={tau}"] = {"worst_error": R, "pair": (lo, hi), "choice": a}
    valid, disconnected = 0, 0
    grid = vec(-1, Q(-1, 2), 0, Q(1, 2), 1)
    for y in product(grid, repeat=5):
        parts = offsets(g, y, rho, 1, Q(2))
        if not parts:
            continue
        valid += 1
        disconnected += int(len(parts) > 1)
        for D, tau in parameters:
            clipped = [(max(-D, l), min(D, h)) for l, h in parts if l <= D and h >= -D]
            if clipped:
                R = checks[f"D={D},tau={tau}"]["worst_error"]
                demand(protected(clipped[0][0], clipped[-1][1], R, tau*tau) is not None,
                       y, D, tau)
    return {"untruncated_r_k": radii, "examples": pieces, "sharp_cases": checks,
            "grid": {"total": len(grid)**5, "compatible_D2": valid,
                     "disconnected_D2": disconnected}}


def eliminate(planes, bounds):
    """Project b*d + a*u <= c onto d by eliminating the reciprocal gain u."""
    lows, highs = [], []
    span = bounds
    for b, a, c in planes:
        if a > 0:
            highs.append((-b/a, c/a))
        elif a < 0:
            lows.append((-b/a, c/a))
        else:
            span = cut(span, b, c)
    for (p, q), (r, s) in product(lows, highs):
        span = cut(span, p-r, s-q)
    return span


def vertices(planes, bounds):
    """Independent check by intersections of lines in the bounded (d,u) plane."""
    all_planes = planes+[(Q(1), Q(0), bounds[1]), (Q(-1), Q(0), -bounds[0])]
    xs = []
    for (p, q, r), (s, t, v) in combinations(all_planes, 2):
        det = p*t-q*s
        if not det:
            continue
        d, u = (r*t-v*q)/det, (p*v-r*s)/det
        if all(b*d+a*u <= c for b, a, c in all_planes):
            xs.append(d)
    return (min(xs), max(xs)) if xs else None


def scanline(left, right, a_lo, a_hi, el, er, k):
    """Linear interpolation at positions 1..n shifted by d in [-1,1]."""
    n = len(left)
    demand(len(right) == n+2 and 0 < a_lo <= a_hi and min(el, er) >= 0 and 0 <= k < n)
    result = []
    for sign in (-1, 1):
        span = (Q(-1), Q(0)) if sign < 0 else (Q(0), Q(1))
        base = right[1:-1]
        slope = [sign*(right[i+1+sign]-base[i]) for i in range(n)]
        for rows in combinations(range(n), n-k):
            planes = [(Q(0), Q(1), Q(1, a_lo)), (Q(0), Q(-1), -Q(1, a_hi))]
            for i, j in product(rows, repeat=2):
                if i != j:
                    planes.append((slope[j]-slope[i], left[i]-left[j]-2*el,
                                   base[i]-base[j]+2*er))
            interval = eliminate(planes, span)
            demand(interval == vertices(planes, span), sign, rows, interval)
            if interval is not None:
                for d in interval:
                    # At the endpoint, directly seek reciprocal gains and a common offset.
                    gain = (Q(1, a_hi), Q(1, a_lo))
                    for b, a, c in planes:
                        gain = cut(gain, a, c-b*d)
                    demand(gain is not None)
                    u = gain[0]
                    v = [u*left[i]-base[i]-slope[i]*d for i in rows]
                    demand(max(v)-min(v) <= 2*(el*u+er))
                result.append(interval)
    return merge(result)


def artificial():
    right = vec(2, 6, 3, 8, 4, 7, 1)
    left = vec(10, 12, 25, 12, 9)
    out = {}
    for k in (0, 1, 2):
        out[f"bounded_k{k}"] = scanline(left, right, 1, 3, Q(1, 8), Q(1, 16), k)
    out["exact_k1"] = scanline(left, right, 1, 3, Q(0), Q(0), 1)
    demand(any(l <= Q(1, 2) <= h for l, h in out["bounded_k1"]))
    demand(any(l <= Q(1, 2) <= h for l, h in out["exact_k1"]))
    right = vec(1, 2, 4, 8, 16, 32, 64)
    left = vec(4, 8, 16, 32, 64)
    for a_lo in (1, 2):
        out[f"gain_min_{a_lo}"] = scanline(left, right, a_lo, 2, Q(0), Q(0), 0)
    demand(out["gain_min_1"] == [(0, 1)] and out["gain_min_2"] == [(0, 0)])
    return out


if __name__ == "__main__":
    record("bounds.json", {"linear": fixed(), "artificial_scanlines": artificial()})
