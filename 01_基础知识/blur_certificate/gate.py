"""PSF-aware contrast certificates. Exact rational checks; no depth matching or raster search."""
from fractions import Fraction as Q

from optical import PSF, Histogram, num


def _affine(width, l, r):
    """Integral of max(0,f,g) for two affine functions on a segment."""
    a, b = (Q(0), *l), (Q(0), *r)
    if max(a) == max(b) == 0:
        return Q(0)
    if any(u == max(a) and v == max(b) for u, v in zip(a, b)):
        return width*(max(a)+max(b))/2
    cuts = {Q(0), Q(1)}
    for i in range(len(a)):
        for j in range(i):
            d, e = a[i]-a[j], b[i]-b[j]
            if d*e < 0:
                cuts.add(d/(d-e))
    cuts = sorted(cuts)
    vals = [max(u+t*(v-u) for u, v in zip(a, b)) for t in cuts]
    return width*sum((y-x)*(u+v)/2 for x, y, u, v in zip(cuts, cuts[1:], vals, vals[1:]))


def _quadratic(width, left, middle, right, depth=7):
    """Bernstein enclosure of max(0,f,g) for quadratic pieces, by exact subdivision."""
    b = [(Q(0), Q(0), Q(0))]+[(u, 2*m-(u+v)/2, v)
                                 for u, m, v in zip(left, middle, right)]
    top = tuple(max(p) for p in zip(*b))
    if top in b or depth <= 0:
        return width*sum(top)/3
    lmid = tuple((3*u+6*m-v)/8 for u, m, v in zip(left, middle, right))
    rmid = tuple((3*v+6*m-u)/8 for u, m, v in zip(left, middle, right))
    return (_quadratic(width/2, left, lmid, middle, depth-1)
            +_quadratic(width/2, middle, rmid, right, depth-1))


def pieces(f, g, s, L, delta, low, high):
    """Exact breakpoints and values of G(v) and F at both possible inverse endpoints."""
    m, M = 1-abs(s)*L, 1+abs(s)*L
    l, r = sorted((-s*low, -s*high))
    l, r = l-delta, r+delta
    start, end = g.knots[0], g.knots[-1]
    cuts = set(g.knots)
    cuts.update([l, r])
    for t in f.knots:
        cuts.add(r+t*(m if t < 0 else M))
        cuts.add(l+t*(M if t < 0 else m))
    cuts = sorted(k for k in cuts if start <= k <= end)

    def inverse_bounds(v):
        xlo = (v-r)/(m if v < r else M)
        xhi = (v-l)/(M if v < l else m)
        return xlo, xhi

    def evaluate(v):
        xlo, xhi = inverse_bounds(v)
        return g.at(v), f.at(xlo)/M, f.at(xhi)/M

    def internal(v):
        xlo, xhi = inverse_bounds(v)
        return min((z/M for t, z in zip(f.knots, f.values) if xlo < t < xhi), default=None)

    return cuts, evaluate, internal


def envelope(f, g, s, L, delta, lo, hi, coef, stop=None):
    """Certified upper. With stop, return None as soon as the test cannot succeed."""
    cuts, value, internal = pieces(f, g, s, L, delta, lo, hi)

    def difference(t):
        y, a, b = value(t)
        return y-coef*a, y-coef*b
    current = difference(cuts[0])
    upper = Q(0)
    for v, w in zip(cuts, cuts[1:]):
        nxt = difference(w)
        if f.psf.n and g.psf.n:
            extra = internal((v+w)/2) if isinstance(f.psf, Histogram) else None
            if extra is None:
                upper += _affine(w-v, current, nxt)
            else:
                # Between crossings, the set of internal knots is fixed.
                left = current+(g.at(v)-coef*extra,)
                right = nxt+(g.at(w)-coef*extra,)
                upper += _affine(w-v, left, right)
        else:
            upper += _quadratic(w-v, current, difference((v+w)/2), nxt)
        if stop is not None and upper >= stop:
            return None
        current = nxt
    return upper


class Gate:
    def __init__(self, spec, data):
        self.H, self.L, self.s, self.delta, self.q = (
            num(spec[k]) for k in ("H", "L", "s", "delta", "q"))
        self.n, self.mode, self.start = spec.get("n", 0), spec.get("treatment", "w1"), spec["left"]
        self.bins = spec["bins"]
        if (min(self.H, self.L, self.delta) < 0 or abs(self.s)*self.L >= 1 or not self.s
                or self.q <= 0 or type(self.bins) is not int or not self.bins > 0
                or self.mode not in ("tv", "w1") or type(self.start) is not int):
            raise ValueError("invalid camera or partition")
        if "histograms" in spec:
            if self.n or "radius" in spec or self.mode != "w1":
                raise ValueError("provide exact histograms with separate W1 budgets")
            self.optics = [Histogram(**h) for h in spec["histograms"]]
        else:
            self.optics = [PSF(r, self.n) for r in spec["radius"]]
        self.uncertainty = list(map(num, spec["psf_w1"]))
        self.drift = list(map(num, spec["drift"]))
        self.values = [list(map(num, view)) for view in data]
        if (any(len(t) != 2 for t in [self.optics, self.uncertainty, self.drift, self.values])
                or any(len(v) != 8 for v in self.values)
                or min(*self.uncertainty, *self.drift) < 0
                or any(x < 0 or x > 1 or x % self.q for v in self.values for x in v)):
            raise ValueError("invalid calibration or samples")
        self.blocks = {}
        self.criteria = self._prepare()

    def _block(self, i, a, width):
        if not self.start <= a < a+width <= self.start+8:
            raise ValueError("outside input")
        key = i, a, width
        if key not in self.blocks:
            self.blocks[key] = self.optics[i].block(a, a+width)
        return self.blocks[key]

    def error(self, i, width):
        p = self.optics[i]
        approximation = p.w1 if self.mode == "w1" else width*p.tv
        return self.uncertainty[i]+approximation+width*(self.drift[i]+self.q/2)

    def _prepare(self):
        candidates = []
        for j in (-2, -1, 0):
            g = self._block(1, j, 1)
            for width in (1, 2, 3):
                for a in range(self.start, self.start+9-width):
                    f = self._block(0, a, width)
                    source = sum(self.values[0][a-self.start:a-self.start+width])
                    target = self.values[1][j-self.start]
                    for coef in (Q(1, 2), Q(3, 4), Q(1), Q(9, 8)):
                        cost = self.error(1, 1)+coef*self.error(0, width)
                        for invert in (0, 1):
                            diff = (target-coef*source if not invert else
                                    1-target-coef*(width-source))
                            threshold = diff-cost
                            if threshold > max(Q(0), 1-coef*width):
                                token = (j, a, width, str(coef), invert)
                                candidates.append((token, f, g, coef, threshold))
        return candidates

    def limits(self, k):
        if type(k) is not int or not 0 <= k < self.bins:
            raise ValueError("invalid cell")
        a = -self.H+2*self.H*k/self.bins
        return a, a+2*self.H/self.bins

    def test(self, k, item):
        token, f, g, coef, threshold = item
        lo, hi = self.limits(k)
        bound = envelope(f, g, self.s, self.L, self.delta, lo, hi, coef, threshold)
        if bound is not None and bound < threshold:
            return dict(cell=k, test=list(token), lower=str(threshold), upper=str(bound))
        return None

    def search(self):
        ruled = []
        for k in range(self.bins):
            lo, hi = self.limits(k)
            center = self.s*(lo+hi)/2

            def priority(item):
                _, f, g, _, threshold = item
                # Affects the search order only. Discarding a cell always needs test(...).
                mismatch = abs(center+g.a-(f.a+f.b-1)/2)
                return mismatch-threshold
            for item in sorted(self.criteria, key=priority):
                _, f, g, _, threshold = item
                # For a flat admissible surface, disjoint supports give integral 1.
                if (f.knots[-1] <= g.knots[0]+center
                        or f.knots[0] >= g.knots[-1]+center):
                    continue
                cert = self.test(k, item)
                if cert:
                    ruled.append(cert)
                    break
        return ruled

    def verify(self, ruled):
        """Recompute each exclusion from its original data and camera envelope."""
        valid = {t[0]: t for t in self.criteria}
        removed = set()
        for record in ruled:
            k = record["cell"]
            token = tuple(record["test"])
            if tuple(map(type, token)) != (int, int, int, str, int):
                raise ValueError("invalid contrast token types")
            item = valid.get(token)
            if item is None or k in removed or self.test(k, item) != record:
                raise ValueError("invalid contrast certificate")
            removed.add(k)
        retained = []
        for k in range(self.bins):
            if k in removed:
                continue
            a, b = self.limits(k)
            if retained and a == retained[-1][1]:
                retained[-1][1] = b
            else:
                retained.append([a, b])
        return [[str(l), str(h)] for l, h in retained]
