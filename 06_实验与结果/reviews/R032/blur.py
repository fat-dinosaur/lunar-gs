"""Independent direct-displacement and upper-envelope checks. Standard library only."""
from fixed import F, content, record, json
from itertools import pairwise, product
from functools import lru_cache
from math import factorial, floor


class Filter:
    """K(v) = sum of overlap lengths in optical displacement coordinates."""
    def __init__(self, edges, masses, a, b):
        assert len(edges) == len(masses)+1 and sum(masses) == 1 and min(masses) >= 0
        self.segments = [(l, r, F(w)/(r-l)) for (l, r), w in zip(pairwise(edges), masses)]
        self.knots = sorted({F(j)-k for j in (a, b) for k in edges})
        self.a, self.b = F(a), F(b)

    @lru_cache(maxsize=100000)
    def __call__(self, v):
        if v <= self.knots[0] or v >= self.knots[-1]:
            return F(0)
        return sum(rho*max(F(), min(r, self.b-v)-max(l, self.a-v))
                   for l, r, rho in self.segments)


@lru_cache(None)
def nominal(R, a, k):
    # Exact triangular masses by native trapezoids, eight bins
    edges = [R*F(j, 4) for j in range(-4, 5)]
    weights = [(r-l)*(2*R-abs(l)-abs(r))/(2*R*R) for l, r in pairwise(edges)]
    return Filter(edges, weights, a, a+k)


def integrate_max(lines):
    # On t in [0,1], a line wins on the intersection of all half-lines
    # where it dominates each competitor. Ties have zero area after dedup.
    lines = set(lines) | {(F(), F())}
    left, right = (max(v[i] for v in lines) for i in (0, 1))
    if (left, right) in lines:
        return (left+right)/2
    area, size = F(), F()
    for a, b in lines:
        lo, hi = F(), F(1)
        for c, d in lines:
            k = (b-a)-(d-c)
            if k > 0:
                lo = max(lo, (c-a)/k)
            elif k < 0:
                hi = min(hi, (c-a)/k)
            elif c > a:
                hi = lo
            if lo >= hi:
                break
        if lo < hi:
            area += (hi-lo)*(a+(b-a)*(lo+hi)/2)
            size += hi-lo
    assert size == 1
    return area


@lru_cache(maxsize=1000)
def geometry(f, g, s, L, d, p, q, internal=True):
    # Inverse range by all four corners, not by a sign case split
    rates = [1-s*L, 1+s*L]
    offset = [min(-s*p, -s*q)-d, max(-s*p, -s*q)+d]
    corners = list(product(rates, offset))
    M = max(rates)
    assert min(rates) > 0
    cuts = set(g.knots)
    cuts.update(offset)
    cuts.update(r*u+c for r, c in corners for u in f.knots)
    bounds = []
    for v in sorted(t for t in cuts if g.knots[0] <= t <= g.knots[-1]):
        xs = [(v-c)/r for r, c in corners]
        bounds.append((v, g(v), min(xs), max(xs)))
    terms = []
    for (u, y, a, b), (v, z, c, e) in pairwise(bounds):
        # Include exactly the reference knots spanning this open segment.
        pairs = [(f(a)/M, f(c)/M), (f(b)/M, f(e)/M)]
        if internal:
            vals = [f(t) for t in f.knots if max(a, c) <= t <= min(b, e)]
            if vals:
                h = min(vals)/M
                pairs.append((h, h))
        terms.append((v-u, y, z, pairs))
    return terms


def bound(f, g, s, L, d, p, q, lam, internal=True, stop=None):
    out = F(0)
    for width, y, z, pairs in geometry(f, g, s, L, d, p, q, internal):
        out += width*integrate_max([(y-lam*a, z-lam*b) for a, b in pairs])
        if stop is not None and out >= stop:
            break
    return out


def positive_power_integral(l, r, gray, slope, origin, degree):
    # Integral of (gray+slope*(x-l)) * max(origin-x,0)^degree.
    t, u = max(F(), origin-l), max(F(), origin-r)
    return ((gray+slope*(origin-l))*(t**(degree+1)-u**(degree+1))/(degree+1)
            -slope*(t**(degree+2)-u**(degree+2))/(degree+2))


def witness(item, data):
    # Direct analytic primitive for a sum of 2 or 4 independent uniforms.
    path = [list(map(F, p)) for p in item["parts"]]
    shift, extra = F(item["shift"]), F(item.get("extra", 0))
    assert abs(shift) <= F(1, 50) and extra >= 0
    h0 = None
    for i, (x, y, h, k, a, b) in enumerate(path):
        assert x < y and 8*abs(k-h) <= y-x and 0 <= min(a, b) <= max(a, b) <= 1
        assert not i or (x, h) == (path[i-1][1], path[i-1][3])
        if x <= 0 <= y:
            h0 = h+(k-h)*(-x)/(y-x)
    assert abs(h0) <= 2
    values = []
    for camera, base in enumerate((F(1,4), F(3,8))):
        bias = F(item["bias"][camera])
        width = F(item["actual"][camera])
        assert abs(width-base)+extra <= F(3,250) and width > 0 and abs(bias) <= F(1,200)
        sides = [width]*2+([extra]*2 if extra else [])
        knots = {}
        scale = F(factorial(len(sides)))
        for t in sides:
            scale *= t
        for mask in product((0, 1), repeat=len(sides)):
            origin = sum((i-F(1,2))*side for i, side in zip(mask, sides))
            knots[origin] = knots.get(origin, 0)+(-1)**sum(mask)
        def sensor(x, h):
            return x+camera*(shift-h)
        assert sensor(path[0][0], path[0][2]) <= -4-max(knots)
        assert sensor(path[-1][1], path[-1][3]) >= 4-min(knots)
        for j in range(-4, 4):
            total = F()
            for x, y, h, k, a, b in path:
                l, r = sensor(x, h), sensor(y, k)
                assert r > l
                if r <= j-max(knots) or l >= j+1-min(knots):
                    continue
                for t, coeff in knots.items():
                    for sign in (1, -1):
                        total += sign*coeff*positive_power_integral(
                            l, r, a, (b-a)/(r-l), j+int(sign > 0)-t, len(sides))
            val = total/scale+bias
            assert 0 <= val <= 1
            assert floor(255*val+F(1,2)) == 255*data[camera][j+4]
            values.append(val)
    return h0, values


def main():
    packet = json.loads(content("proof.json"))
    assert packet["spec"] == dict(H=2, L="1/8", s=1, delta="1/50", left=-4, bins=64,
                                 drift=["1/200"]*2, radius=["1/4","3/8"], q="1/255", n=8,
                                 psf_w1=["1/250"]*2, treatment="w1")
    observations = [list(map(F, a)) for a in packet["data"]]
    assert [[255*x for x in y] for y in observations] == [
        [55,55,55,62,194,201,201,201], [56,56,57,172,202,202,202,202]]
    replay = [witness(item, observations) for item in packet["witnesses"]]
    assert len(replay) == 6
    print("six witnesses OK", flush=True)
    terms = {}
    for j, a, n, lam, inv in product((-2,-1,0), range(-4,4), (1,2,3),
                                     (F(1,2), F(3,4), F(1), F(9,8)), (0,1)):
        if a+n > 4:
            continue
        cost = ((1+lam*n)*(F(1,200)+F(1,510))+(1+lam)/250+F(1,256)+lam/384)
        obs = observations[1][j+4]-lam*sum(observations[0][a+4:a+n+4])
        threshold = (1-lam*n-obs if inv else obs)-cost
        if threshold > max(0,1-lam*n):
            terms[j,a,n,str(lam),inv] = threshold
    cuts, audit, margins = set(), [], []
    for c in packet["exclusions"]:
        k = c["cell"]
        key = tuple(c["test"])
        j, a, n, raw, inv = key
        lam = F(raw)
        p, q = F(k-32,16), F(k-31,16)
        y = bound(nominal(F(1,4), a,n), nominal(F(3,8), j,1), F(1), F(1,8), F(1,50), p,q,lam)
        assert terms[key] == F(c["lower"]) > y == F(c["upper"])
        assert 0 <= k < 64 and k not in cuts
        cuts.add(k)
        gap = terms[key]-y
        audit.append((k, c["test"], terms[key], y, gap))
        if p <= F(1,4):
            margins.append((gap/(1+n*lam), gap/(1+lam), k))
    kept = set(range(64))-cuts
    assert kept == set(range(37,57))
    print("44 exclusions OK", len(terms), flush=True)
    trials = 0
    # Rescan all potentially positive contrasts for the uncut cells.
    closest = None
    for k in sorted(kept):
        for (j,a,n,raw,inv),threshold in terms.items():
            f, g = nominal(F(1,4), a,n), nominal(F(3,8), j,1)
            p, q = F(k-32,16), F(k-31,16)
            value = bound(f,g,F(1),F(1,8),F(1,50),p,q,F(raw),stop=threshold)
            assert value >= threshold
            trials += 1
            # Partial sums above the threshold suffice to disprove an exclusion.
            probe = (value-threshold,k)
            closest = min(closest,probe) if closest else probe
    return dict(cuts=audit, retained=sorted(kept), harmful_cells=len(margins),
                brightness=min((x,k) for x,y,k in margins), optics=min((y,k) for x,y,k in margins),
                heights=[h for h,_ in replay], long_gain=[F(16,5)*(h-F(4,5)) for h,_ in replay],
                max_code_deviation=max(abs(255*x-floor(255*x+F(1,2))) for h,arr in replay for x in arr),
                retained_checks=trials, smallest_partial_slack=closest)


if __name__ == "__main__":
    record("blur", main())
