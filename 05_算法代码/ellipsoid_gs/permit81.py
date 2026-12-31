"""R394. Closed opacity intervals for shared two-view insertion. Depth in metres."""
from dataclasses import dataclass
import numpy as np

LOW, HIGH = .0002, .9998
CAP = .95
MIN = .1


def intervals(coeff, lo, hi):
    """Intersect c0+c1*a+c2*a*a>=0. Keep isolated roots and open gaps."""
    c = np.asarray(coeff, float).reshape((-1, 3))
    if not np.isfinite(c).all() or not np.isfinite([lo, hi]).all():
        raise ValueError('nonfinite bounds')
    if lo > hi:
        return []
    if not len(c):
        return [(float(lo), float(hi))]
    C, B, A = c.T
    if np.any((A == 0) & (B == 0) & (C < 0)):
        return []
    for sign in (1, -1):
        take = (A == 0) & (sign*B > 0)
        if np.any(take):
            roots = -C[take]/B[take]
            if sign > 0:
                lo = max(lo, roots.max())
            else:
                hi = min(hi, roots.min())
    if lo > hi:
        return []
    q = A != 0
    a, b, d = A[q], B[q], C[q]
    disc = b*b-4*a*d
    if not np.isfinite(disc).all():
        raise ArithmeticError("discriminant")
    # Recover the sign for cancellation, with exact ratios of the input floats.
    uncertain = (disc == 0) | (abs(disc) < 1.e-13*(b*b+abs(4*a*d)))
    for i in np.flatnonzero(uncertain & (a*d != 0)):
        from fractions import Fraction as F
        disc[i] = float(F(b[i])**2-4*F(a[i])*F(d[i]))
    if np.any((a < 0) & (disc < 0)):
        return []
    use = (a < 0) | (disc > 0)
    a, b, d, disc = (v[use] for v in (a, b, d, disc))
    if not len(a):
        return [(float(lo), float(hi))]
    t = -.5*(b+np.copysign(np.sqrt(disc), b))
    x1 = t/a
    x2 = np.divide(d, t, out=x1.copy(), where=(t != 0) & (disc > 0))
    left, right = np.minimum(x1, x2), np.maximum(x1, x2)
    inside = a < 0
    if inside.any():
        lo = max(lo, left[inside].max())
        hi = min(hi, right[inside].min())
    if lo > hi:
        return []
    # Remove the union of strictly open forbidden gaps. Equal endpoints survive.
    holes = (~inside) & (left < hi) & (right > lo)
    result = []
    for l, h in sorted(zip(left[holes], right[holes])):
        if h <= lo:
            continue
        if l >= lo:
            result.append((float(lo), float(l)))
        lo = max(lo, h)
        if lo > hi:
            break
    if lo <= hi:
        result.append((float(lo), float(hi)))
    return result


def fit(r, x, B, parts):
    """Best real a,c and SSE reduction. r=old residual, x=Tg, B=suffix colour."""
    r, x, B = (np.asarray(w, float).ravel() for w in (r, x, B))
    if not parts or not (r.shape == x.shape == B.shape):
        raise ValueError("empty intervals or shape")
    xx = x@x
    if xx == 0:
        return min(lo for lo, hi in parts), LOW, 0.
    m = (x@(B*x))/xx
    t = (x@r)/xx
    # Interior: residual r-t*x-a*x*(m-B). Also check both fixed-colour rays.
    trials = [0.]
    for c in (LOW, HIGH, m):
        h = x*(c-B)
        den = h@h
        if den > 0:
            trials.append(float(h@(r-t*x if c == m else r)/den))
        if c != m:
            trials.append(t/(c-m))
    best = (-np.inf, 0., LOW)
    for lo, hi in parts:
        if not 0 <= lo <= hi:
            raise ValueError('opacity domain')
        for a in {lo, hi, *(max(lo, min(hi, v)) for v in trials)}:
            color = max(LOW, min(HIGH, m+t/a)) if a > 0 else LOW
            diff = x*(a*(color-B))
            gain = (2*r-diff)@diff
            best = max(best, (float(gain), -float(a), float(color)))
    return -best[1], best[2], best[0]


def quadratic(c, h, k, j, l):
    """c + k*a/(1+h*a) - l*a/(1+j*a) >= 0, after clearing denominators."""
    return np.column_stack((c, c*(h+j)+k-l, c*h*j+k*j-l*h))


@dataclass
class Rule:
    original: np.ndarray
    mask: np.ndarray
    point: float
    edge: float
    width: int
    offset: int = 4

    @classmethod
    def make(cls, frame, mask, point, edge, offset=4):
        m = np.asarray(mask, bool)
        if m.shape != frame.Z.shape or np.any(m & (frame.W <= 1.e-6)):
            raise ValueError('unsupported baseline')
        if min(point, edge) < 0 or offset < 1 or not np.isfinite([point,edge]).all():
            raise ValueError('bad tolerance')
        return cls(frame.Z.ravel().copy(), m.ravel().copy(), point, edge, m.shape[-1], offset)

    def check(self, frame):
        if np.any(self.mask & (frame.W.ravel() <= 1.e-6)):
            raise ValueError('lost protected ray')
        dz = frame.Z.ravel()-self.original
        p = np.flatnonzero(self.mask)
        e = p[p%self.width+self.offset < self.width]
        e = e[self.mask[e+self.offset]]
        dp = float(abs(dz[p]).max(initial=0.))
        de = float(abs(dz[e]-dz[e+self.offset]).max(initial=0.))
        return dict(point=dp, edge=de, ok=dp <= self.point and de <= self.edge,
                    points=len(p), edges=len(e))

    def coefficients(self, frame, pix, dw, dm):
        """pix sorted, unique across both eyes. Edges may leave the footprint."""
        hit = self.mask[pix]
        p = pix[hit]
        if not len(p):
            return np.empty((0, 3))
        z = frame.Z.ravel()
        w = frame.W.ravel()[p]
        if np.any(w <= 1.e-6):
            raise ValueError('lost protection')
        h = dw[hit]/w
        k = (dm[hit]-z[p]*dw[hit])/w
        delta = z[p]-self.original[p]
        rows = []
        for sign in (-1, 1):
            bound = self.point+sign*delta
            rows.append(np.column_stack((bound, bound*h+sign*k, np.zeros_like(k))))
        # Take both directions of incidence, always evaluate oriented left -> right.
        o = self.offset
        edges = np.union1d(p[p%self.width+o < self.width], p[p%self.width >= o]-o)
        edges = edges[self.mask[edges] & self.mask[edges+o]]
        if len(edges):
            def pick(q):
                ix = np.searchsorted(p, q)
                sentinel = np.r_[p, -1]
                ix[sentinel[ix] != q] = len(p)
                return np.r_[h, 0.][ix], np.r_[k, 0.][ix]
            h1, k1 = pick(edges)
            h2, k2 = pick(edges+o)
            d = (z[edges]-self.original[edges])-(z[edges+o]-self.original[edges+o])
            for sign in (-1, 1):
                rows.append(quadratic(self.edge+sign*d, h1, sign*k1, h2, sign*k2))
        return np.concatenate(rows)


def prefix(coeff, cap=CAP):
    """Deliberate monotonicity assumption used only as a control."""
    lo, hi = 0., cap
    def ok(a):
        return np.all(coeff @ np.array([1., a, a*a]) >= 0)
    if ok(cap):
        return [(0., cap)]
    for _ in range(52):
        mid = (lo+hi)*.5
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return [(0., lo)]


def stored(r, x, back, parts, floor=MIN):
    """Real optimum per segment, then test bounding float32 neighbours. No tolerance added."""
    best = None
    for lo, hi in parts:
        lo = max(floor, lo)
        if lo > hi:
            continue
        optimum = fit(r, x, back, [(lo, hi)])[0]
        a32 = np.float32(optimum)
        for a in (a32, np.nextafter(a32, np.float32(-np.inf)),
                  np.nextafter(a32, np.float32(np.inf))):
            a = float(a)
            if not lo <= a <= hi or a <= 0:
                continue
            den = x@x
            c = (x@(r/a+x*back))/den if den > 0 else LOW
            c = float(np.clip(np.float32(c), np.nextafter(np.float32(LOW), np.float32(1)),
                              np.nextafter(np.float32(HIGH), np.float32(0))))
            d = x*(a*(c-back))
            result = (float((2*r-d)@d), -a, c)
            if best is None or result > best:
                best = result
    return None if best is None else (-best[1], best[2], best[0])
