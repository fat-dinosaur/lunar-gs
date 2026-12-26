"""TA01 exact ranking envelopes. No offsets are estimated, retained or returned."""
from bisect import bisect_right
from fractions import Fraction as Q
from functools import lru_cache
from math import lcm, nextafter, inf


def hull(pairs):
    pairs = tuple(pairs)
    return min(v[0] for v in pairs), max(v[1] for v in pairs)


def average(pairs):
    pairs = tuple(pairs)
    return tuple(sum(col, Q())/len(pairs) for col in zip(*pairs))


def outward(pair):
    def rounded(x, sign):
        f = float(x)
        return nextafter(f, sign*inf) if (Q(f)-x)*sign < 0 else f
    return [rounded(pair[0], -1), rounded(pair[1], 1)]


class Form:
    """Sum s*abs(c+a*x+b*y). Absorb positive weights into c,a,b."""
    def __init__(self, lines):
        lines = list(lines)
        self.den = lcm(*(v.denominator for _, *row in lines for v in row))
        self.rows = [(s, *(int(x*self.den) for x in row)) for s, *row in lines]

    def value(self, x, y, z):
        """Exact homogeneous vertex coordinates (x/z,y/z)."""
        return Q(sum(s*abs(c*z+a*x+b*y) for s, c, a, b in self.rows), self.den*abs(z))


class Square:
    """Extrema on a nested L-infinity square by the line arrangement."""
    def __init__(self, lines, cap):
        f = self.f = Form(lines)
        self.cap = cap
        # Skip lines that cannot cut even the maximum square. Keep all terms in f.
        cuts = self.cuts = [(c, a, b) for _, c, a, b in f.rows
                            if (a or b) and abs(c) <= cap*(abs(a)+abs(b))]
        events = [(Q(), f.value(0, 0, 1))]
        for i, (c, a, b) in enumerate(cuts):
            for k, u, v in cuts[:i]:
                z = a*v-b*u
                x, y = b*k-c*v, c*u-a*k
                if z and max(abs(x), abs(y)) <= cap*abs(z):
                    events.append((Q(max(abs(x), abs(y)), abs(z)), f.value(x, y, z)))
        self.radii, self.extrema = [], []
        lo = hi = events[0][1]
        for r, val in sorted(events):
            lo, hi = min(lo, val), max(hi, val)
            self.radii.append(r)
            self.extrema.append((lo, hi))

    def bounds(self, radius):
        if not 0 <= radius <= self.cap:
            raise ValueError("outside registered square")
        p, q = radius.numerator, radius.denominator
        values = list(self.extrema[bisect_right(self.radii, radius)-1])
        for t in (p, -p):
            for h in (p, -p):
                values.append(self.f.value(t, h, q))
            for c, a, b in self.cuts:
                y = -c*q-a*t
                if b and abs(y) <= p*abs(b):
                    values.append(self.f.value(t*b, y, q*b))
                x = -c*q-b*t
                if a and abs(x) <= p*abs(a):
                    values.append(self.f.value(x, t*a, q*a))
        return min(values), max(values)


class Segment:
    """Exact 1-D envelope on a prefix of [left,right]."""
    def __init__(self, lines, left, right):
        self.left, self.right = left, right
        f = self.f = Form(lines)
        roots = sorted({Q(-c, a) for _, c, a, _ in f.rows
                        if a and left <= Q(-c, a) <= right})
        self.knots, self.extrema = [], []
        lo = hi = self.at(left)
        for r in [left, *roots]:
            v = self.at(r)
            lo, hi = min(lo, v), max(hi, v)
            self.knots.append(r)
            self.extrema.append((lo, hi))

    def at(self, x):
        return self.f.value(x.numerator, 0, x.denominator)

    def bounds(self, r):
        if not self.left <= r <= self.right:
            raise ValueError("outside registered segment")
        lo, hi = self.extrema[bisect_right(self.knots, r)-1]
        v = self.at(r)
        return min(lo, v), max(hi, v)


def scalar(lines, cap):
    lines = list(lines)
    plus = Segment(lines, 0, cap)
    minus = Segment(((s, c, -a, 0) for s, c, a, _ in lines), 0, cap)
    return lambda t: hull((plus.bounds(t), minus.bounds(t)))


class Rays:
    """Eight joint radial paths on two segments, no interpolation between azimuths."""
    def __init__(self, tracks):
        self.parts = []
        for j in range(8):
            inner, outer = [], []
            for w, state, _ in terms(tracks):
                v, u, h = state[0], state[1+j], state[9+j]
                s = 1 if w > 0 else -1
                a, b = abs(w)*(u-v)/10, abs(w)*(h-u)/40
                inner.append((s, abs(w)*v, a, 0))
                outer.append((s, abs(w)*u-10*b, b, 0))
            self.parts.append((Segment(inner, 0, 10), Segment(outer, 10, 50)))

    def ring(self, r):
        values = [pair[int(r > 10)].at(r) for pair in self.parts]
        return min(values), max(values)

    def bounds(self, r):
        result = [p.bounds(min(r, 10)) for p, _ in self.parts]
        if r > 10:
            result.extend(q.bounds(r) for _, q in self.parts)
        return hull(result)


def terms(tracks):
    for subjects in tracks:
        w = Q(1, len(tracks)*len(subjects))
        for pair, shape in subjects:
            yield w, pair[0], shape
            yield -w, pair[1], shape


def forms(tracks, kind):
    for subjects in tracks:
        w = Q(1, len(tracks)*len(subjects))
        for pair, (k, x, q) in subjects:
            if kind.startswith("gradient"):
                slopes = [((v[1]-v[5])/20, (v[3]-v[7])/20) for v in pair]
                if kind == "gradient_mean":
                    slopes = [average(slopes)]*2
            else:
                axes = dict(constant=(k, 0), linear=(x, 0), quadratic=(q, 0),
                            affine=((k-x)/2, (k+x)/2))
                slopes = [axes[kind]]*2
            for s, v, (a, b) in zip((1, -1), pair, slopes, strict=True):
                yield s, w*v[0], w*a, w*b


def describe(fn, budgets, all_axis=False):
    """Nested ranges. Bracket the first tie and infimum for strict reversal."""
    bound = lru_cache(maxsize=None)(fn)
    base, high = bound(0)
    if base != high:
        raise ArithmeticError("zero budget is not a singleton")
    end = budgets[-1]
    output = dict(bounds_m={str(t): outward(bound(t)) for t in budgets})
    if all_axis:
        output["whole_axis_m"] = outward(bound(end))
    if not base:
        return dict(**output, status="nominal_tie")
    sign = 1 if base > 0 else -1

    def crossing(strict):
        def meets(tick):
            low, high = bound(Q(tick, 1000))
            margin = low if sign > 0 else -high
            return margin < 0 if strict else margin <= 0
        lo, hi = 0, 1000*end
        if not meets(hi):
            return dict(status="never" if all_axis else "not_reached")
        while hi-lo > 1:
            mid = (lo+hi)//2
            if meets(mid):
                hi = mid
            else:
                lo = mid
        return dict(status="bracketed", budget_mm=[lo, hi],
                    at_lower_m=outward(bound(Q(lo, 1000))),
                    at_upper_m=outward(bound(Q(hi, 1000))))

    return dict(**output, tie=crossing(False), reverse=crossing(True))
