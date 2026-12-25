"""SN01. Exact paired MAE under a common offset and slope per passage.

Only standard library. Public entry points: track, combine, bounds, critical and
separate_fit (diagnostic only). Units are metres for heights, km for x.
"""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from math import gcd, lcm
from typing import NamedTuple


def number(x):
    """Treat floats as displayed decimal inputs. No implicit binary rounding."""
    if isinstance(x, F):
        return x
    try:
        return F(str(x))
    except (ValueError, ZeroDivisionError, TypeError) as exc:
        raise ValueError("expected a finite real scalar") from exc


def vector(xs, n):
    items = tuple(map(number, xs))
    if len(items) != n:
        raise ValueError("length mismatch")
    return items


def integerize(vals):
    d = lcm(*(x.denominator for x in vals))
    return d, tuple(x.numerator * (d // x.denominator) for x in vals)


def weights_for(weights, n):
    w = vector(weights, n) if weights is not None else (F(1),) * n
    if min(w) < 0 or sum(w) == 0:
        raise ValueError("weights must be nonnegative with positive mass")
    return w


class Setting(NamedTuple):
    c: F
    s: F


@dataclass(frozen=True)
class Bounds:
    lower: F
    nominal: F
    upper: F
    argmin: tuple[Setting, ...]
    argmax: tuple[Setting, ...]


@dataclass(frozen=True)
class Flip:
    tie: F | None
    reverse: F | None


@dataclass(frozen=True)
class Fit:
    mae_a: F
    mae_b: F
    setting_a: Setting
    setting_b: Setting

    @property
    def difference(self):
        return self.mae_b - self.mae_a


def _abc(p, q, r):
    """Primitive integer line p*u + q*v = r."""
    d = gcd(p, q, r)
    if p < 0 or (p == 0 and q < 0):
        d = -d
    return p // d, q // d, r // d


def _vertices(lines):
    """Finite intersections in homogeneous coordinates (i,j,k), k positive."""
    points = set()
    for (p, q, r), (a, b, c) in combinations(lines, 2):
        k = p * b - a * q
        if k:
            i, j = r * b - c * q, p * c - a * r
            d = gcd(i, j, k) * (1 if k > 0 else -1)
            points.add((i // d, j // d, k // d))
    return sorted(points)


def _sides(lines):
    """Affine paths (x0+x1*r, y0+y1*r)/d on the moving square boundary."""
    for sx in (-1, 1):
        for sy in (-1, 1):
            yield 0, sx, 0, sy, 1
    for p, q, h in lines:
        for sign in (-1, 1):
            if q:
                yield 0, sign * q, h, -p * sign, q
            if p:
                yield h, -q * sign, 0, sign * p, p


def _location(path, r):
    a, b, c, d, e = path
    m, n = r.numerator, r.denominator
    x, y = a * n + b * m, c * n + d * m
    if max(abs(x), abs(y)) > abs(e) * m:
        return None
    return (x, y, e * n) if e > 0 else (-x, -y, -e * n)


def _get_radius(r):
    if r is None:
        return None
    t = number(r)
    if t < 0:
        raise ValueError("radius must be nonnegative")
    return t


class _Track:
    def __init__(self, a, b, x, w, C, S, edge):
        self.C, self.S, self.edge = C, S, edge
        self.n = len(a)
        self._a, self._b, self._x = a, b, x
        self._w = integerize(w)[1]
        self._sum_w = sum(self._w)
        slope = tuple(S * t for t in x)
        scale, vals = integerize(a + b + slope + (F(0) if edge else C,))
        n = self.n
        self._den = scale * self._sum_w
        p = vals[-1]
        self._p = p
        self._rows = tuple(zip(vals[:n], vals[n : 2 * n], vals[2 * n : -1], self._w, strict=True))
        # Axes make every cell pointed. Diagonals add all moving-corner events.
        lines = {(1, 0, 0), (0, 1, 0), (1, 1, 0), (1, -1, 0)}
        for u, v, q, _ in self._rows:
            if p or q:
                lines.update((_abc(p, q, u), _abc(p, q, v)))
        self._paths = tuple(_sides(sorted(lines)))
        self._vertices = []
        for pt in _vertices(sorted(lines)):
            i, j, k = pt
            r = F(max(abs(i), abs(j)), k)
            a_loss, b_loss = self._loss(pt)
            self._vertices.append((r, pt, a_loss, b_loss))
        self._vertices.sort()
        # Running minimum and maximum among already enclosed stationary vertices.
        self._prefix = []
        self._knots = []
        low = high = None
        for r, pt, av, bv in self._vertices:
            item = (bv - av, pt)
            low = item if low is None else min(low, item)
            high = item if high is None else max(high, item)
            if self._knots and self._knots[-1] == r:
                self._prefix[-1] = low, high
            else:
                self._knots.append(r)
                self._prefix.append((low, high))
        self._nominal = self._prefix[0][0][0]

    def _loss(self, pt):
        i, j, k = pt
        c = self._p * i
        av = bv = 0
        for a, b, q, w in self._rows:
            h = c + q * j
            av += w * abs(a * k - h)
            bv += w * abs(b * k - h)
        den = k * self._den
        return F(av, den), F(bv, den)

    def _diff(self, pt):
        av, bv = self._loss(pt)
        return bv - av

    def _setting(self, pt):
        i, j, k = pt
        return Setting(F(0) if self.edge else self.C * i / k, self.S * j / k)

    def score(self, c=0, s=0):
        """Direct physical B-minus-A replay. Does not enforce a budget."""
        c, s = number(c), number(s)
        if self.edge:
            c = F(0)
        return (
            sum(
                w * (abs(b - c - s * x) - abs(a - c - s * x))
                for a, b, x, w in zip(self._a, self._b, self._x, self._w, strict=True)
            )
            / self._sum_w
        )

    def _extrema(self, r):
        if r is None or r >= self._knots[-1]:
            return self._prefix[-1]
        low, high = self._prefix[bisect_right(self._knots, r) - 1]
        if not r:
            return low, high
        for path in self._paths:
            pt = _location(path, r)
            if pt:
                item = self._diff(pt), pt
                low, high = min(low, item), max(high, item)
        return low, high

    def bounds(self, radius=1):
        """Attained joint limits. None frees each direction of positive scale."""
        low, high = self._extrema(_get_radius(radius))
        return Bounds(
            low[0], self._nominal, high[0], (self._setting(low[1]),), (self._setting(high[1]),)
        )

    def critical(self):
        return combine([self]).critical()

    def separate_fit(self, radius=1):
        """Different nuisance fits against the reference. Not the paired score."""
        r = _get_radius(radius)
        av, bv = (None, None)

        def use(pt, a, b):
            nonlocal av, bv
            av = (a, pt) if av is None else min(av, (a, pt))
            bv = (b, pt) if bv is None else min(bv, (b, pt))

        for t, pt, a, b in self._vertices:
            if r is not None and t > r:
                break
            use(pt, a, b)
        if r is not None:
            for path in self._paths:
                pt = _location(path, r)
                if pt:
                    use(pt, *self._loss(pt))
        return Fit(av[0], bv[0], self._setting(av[1]), self._setting(bv[1]))

    def _pieces(self, lo, hi, sign):
        """Affine candidates for max(sign * difference) on a knot-free interval."""
        prefix = self._prefix[bisect_right(self._knots, lo) - 1]
        fixed = sign * prefix[int(sign > 0)][0]
        pairs = {(fixed, fixed)}
        for path in self._paths:
            a, b = _location(path, lo), _location(path, hi)
            if a and b:
                pairs.add((sign * self._diff(a), sign * self._diff(b)))
        return pairs


def track(a, b, y, x, *, C=1, S=0, weights=None, edges=None):
    """A single common-support track. Supply x in km, C in m and S in m/km.
    Point mode by default. For adjacent height differences edges must be an
    explicit length n-1 bool mask. Weights index points or all n-1 edges.
    """
    C, S = number(C), number(S)
    if C < 0 or S < 0:
        raise ValueError("scales cannot be negative")
    n = len(y)
    if not n:
        raise ValueError("empty passage")
    aa, bb, yy, xx = (vector(v, n) for v in (a, b, y, x))
    ra = tuple(ai - yi for ai, yi in zip(aa, yy))
    rb = tuple(bi - yi for bi, yi in zip(bb, yy))
    edge = edges is not None
    if edge:
        if n < 2 or len(edges) != n - 1:
            raise ValueError("one edge flag required per consecutive pair")
        if not all(
            isinstance(v, bool)
            or (type(v).__module__ == "numpy" and type(v).__name__ in ("bool_", "bool"))
            for v in edges
        ):
            raise ValueError("edge flags must be boolean")

        def dif(t):
            return tuple(y - x for x, y in zip(t, t[1:]))

        ra, rb, xx = map(dif, (ra, rb, xx))
        w = tuple(
            weight if keep else F(0) for weight, keep in zip(weights_for(weights, n - 1), edges)
        )
    else:
        w = weights_for(weights, n)
    if not sum(w):
        raise ValueError("no positive weight on supported observations")
    args = (tuple(value for value, wi in zip(v, w) if wi) for v in (ra, rb, xx, w))
    return _Track(*args, C, S, edge)


class _Study:
    def __init__(self, tracks, weights):
        self.tracks = tracks
        den = sum(weights)
        self.weights = tuple(w / den for w in weights)
        self._nominal = self._mean(t._nominal for t in tracks)

    def _mean(self, seq):
        return sum(v * w for v, w in zip(seq, self.weights, strict=True))

    def bounds(self, radius=1):
        rows = [t.bounds(radius) for t in self.tracks]
        return Bounds(
            self._mean(p.lower for p in rows),
            self._nominal,
            self._mean(p.upper for p in rows),
            tuple(p.argmin[0] for p in rows),
            tuple(p.argmax[0] for p in rows),
        )

    def score(self, settings):
        """Replay one (c,s) per independent track."""
        return self._mean(t.score(*z) for t, z in zip(self.tracks, settings, strict=True))

    def critical(self):
        """Minimum tie radius and infimum of strict reversal radii.
        None means no such radius. Starting tied gives (0,None).
        """
        if self._nominal == 0:
            return Flip(F(0), None)
        sign = 1 if self._nominal < 0 else -1
        knots = sorted({r for t in self.tracks for r in t._knots})
        values = {}

        def level(i):
            if i not in values:
                values[i] = self._mean(
                    sign * t._extrema(knots[i])[int(sign > 0)][0] for t in self.tracks
                )
            return values[i]

        def first(strict):
            test = (lambda v: v > 0) if strict else (lambda v: v >= 0)
            a, b = 0, len(knots) - 1
            if not test(level(b)):
                return None
            while a + 1 < b:
                m = (a + b) // 2
                if test(level(m)):
                    b = m
                else:
                    a = m
            lo, hi = knots[a], knots[b]
            if level(b) == 0:
                # On this interval the envelope is convex and starts negative.
                return hi
            options = [t._pieces(lo, hi, sign) for t in self.tracks]
            u = F(1)
            # u=(r-lo)/(hi-lo). An active positive affine minorant has a
            # positive slope. Its root either solves the problem or eliminates
            # that line from all subsequent active choices.
            while True:
                active = [
                    max(group, key=lambda pair: pair[0] + u * (pair[1] - pair[0]))
                    for group in options
                ]
                left = self._mean(pair[0] for pair in active)
                right = self._mean(pair[1] for pair in active)
                val = left + u * (right - left)
                if val == 0:
                    return lo + u * (hi - lo)
                assert val > 0 and left <= 0 and right > left
                nxt = -left / (right - left)
                assert 0 <= nxt < u
                u = nxt

        tie = first(False)
        reverse = first(True)
        return Flip(tie, reverse)


def combine(tracks, *, weights=None):
    """Nonempty list of independent passages, equal passage weights by default."""
    items = tuple(tracks)
    if not items or not all(isinstance(t, _Track) for t in items):
        raise ValueError("need one or more tracks")
    if len({p.edge for p in items}) != 1:
        raise ValueError("do not mix absolute and adjacent MAE")
    w = weights_for(weights, len(items))
    if min(w) == 0:
        raise ValueError("passage weights must be positive")
    return _Study(items, w)
