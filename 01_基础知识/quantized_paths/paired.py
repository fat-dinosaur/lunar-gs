"""Exact paired MAE/MSE perturbation ranges. The sign is always loss(B)-loss(A).

Inputs are metres. Finite binary floats are interpreted as their exact binary values.
Pass strings or Fraction for exact decimal inputs. No data access or external state.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite, lcm, nextafter
from numbers import Integral

import numpy as np


def rational(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("booleans are not heights")
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            raise ValueError("active entries must be finite")
        return Fraction(*value.as_integer_ratio())
    if isinstance(value, (Fraction, str)):
        return Fraction(value)
    raise TypeError("use scalar integer, float, decimal string, or Fraction")


def _out(x, direction):
    f = float(x)
    if not isfinite(f):
        raise OverflowError("cannot display the exact value in binary64")
    return nextafter(f, direction*inf) if direction*(Fraction(f)-x) < 0 else f


@dataclass(frozen=True)
class Result:
    kind: str
    metric: str
    count: int | tuple
    exact: tuple
    argmin_exact: tuple
    argmax_exact: tuple
    independent_exact: tuple

    @property
    def lower(self):
        return _out(self.exact[0], -1)

    @property
    def nominal(self):
        return float(self.exact[1])

    @property
    def upper(self):
        return _out(self.exact[2], 1)

    @property
    def independent(self):
        lo, hi = self.independent_exact
        return _out(lo, -1), _out(hi, 1)

    def _array(self, e):
        if isinstance(self.count, tuple):
            return tuple(np.array(part, dtype=float) for part in e)
        return np.array(e, dtype=float)

    @property
    def argmin(self):
        return self._array(self.argmin_exact)

    @property
    def argmax(self):
        return self._array(self.argmax_exact)

    def reversed(self):
        return Result(self.kind, self.metric, self.count, tuple(-v for v in self.exact[::-1]),
                      self.argmax_exact, self.argmin_exact,
                      tuple(-v for v in self.independent_exact[::-1]))


def _mask(x, size):
    if x is None:
        return (True,)*size
    seq = tuple(x)
    if len(seq) != size or any(not isinstance(v, (bool, np.bool_)) for v in seq):
        raise ValueError("use boolean masks of the declared length")
    return tuple(map(bool, seq))


def _prepare(a, b, y, *, kind, edges=None, valid=None):
    a, b, y = tuple(a), tuple(b), tuple(y)
    n = len(y)
    if not n or len(a) != n or len(b) != n:
        raise ValueError("equal, nonempty one-dimensional lists required")
    keep = _mask(valid, n)
    if kind == "point":
        if edges is not None:
            raise ValueError("use only valid for point scores")
        include = keep
        active = keep
    elif kind == "edge":
        include = tuple(x and keep[i] and keep[i+1] for i, x in enumerate(_mask(edges, n-1)))
        active = tuple(x or y0 for x, y0 in zip((False,)+include, include+(False,), strict=True))
    else:
        raise ValueError("kind must be point or edge")
    if not any(include):
        raise ValueError("no active term in this pass")

    def residual(z):
        return tuple(rational(z[i])-rational(y[i]) if active[i] else Fraction(0) for i in range(n))

    return residual(a), residual(b), include


def _runs(include):
    """Yield consecutive runs of active edge indices [i,j), with vertices i through j."""
    start = None
    for j, on in enumerate(include+(False,)):
        if on and start is None:
            start = j
        if not on and start is not None:
            yield start, j
            start = None


def _path_max(a, b, u):
    """a,b are integer edge residuals. u are vertex radii. Single uninterrupted run."""
    n = len(u)
    states = [None]*n
    states[-1] = {-u[-1], u[-1]}
    for i in range(n-2, -1, -1):
        # Interior predecessor candidates align the A residual exactly.
        states[i] = {-u[i], u[i]}
        states[i].update(s-a[i] for s in states[i+1] if abs(s-a[i]) <= u[i])
    scores = {t: 0 for t in states[0]}
    previous = []
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        new, pred = {}, {}
        for s in states[i+1]:
            candidates = (-u[i], u[i], s-x) if abs(s-x) <= u[i] else (-u[i], u[i])
            new[s], pred[s] = max((scores[t]+abs(y-s+t)-abs(x-s+t), t) for t in candidates)
        scores = new
        previous.append(pred)
    value, last = max((v, t) for t, v in scores.items())
    path = [last]
    for pred in reversed(previous):
        path.append(pred[path[-1]])
    return value, path[::-1]


def _solve(prepared, u, kind, metric):
    ra, rb, include = prepared
    n = len(ra)
    if isinstance(u, (tuple, list, np.ndarray)):
        radii = tuple(map(rational, u))
    else:
        radii = (rational(u),)*n
    if len(radii) != n or min(radii) < 0:
        raise ValueError("nonnegative common or per-vertex radii required")
    if metric not in ("mae", "mse"):
        raise ValueError("metric must be mae or mse")
    scale = lcm(*(x.denominator for x in ra+rb+radii))

    def ticks(seq):
        return [x.numerator*(scale//x.denominator) for x in seq]

    def terms(seq):
        z = ticks(seq)
        return z if kind == "point" else [b-a for a, b in zip(z, z[1:])]

    a, b, u = terms(ra), terms(rb), ticks(radii)
    count = sum(include)
    den = count*(scale if metric == "mae" else scale*scale)
    nominal = free_min = free_max = 0
    linear = [0]*n
    low, high = [0]*n, [0]*n
    for i, on in enumerate(include):
        if not on:
            continue
        x, y = a[i], b[i]
        r = u[i] if kind == "point" else u[i]+u[i+1]
        if metric == "mae":
            val = abs(y)-abs(x)
            left, right = abs(y+r)-abs(x+r), abs(y-r)-abs(x-r)
            if kind == "point":
                low[i], high[i] = (-r, r) if left <= right else (r, -r)
        else:
            val, gain = y*y-x*x, 2*(x-y)
            left, right = val-r*gain, val+r*gain
            if kind == "point":
                linear[i] += gain
            else:
                linear[i] -= gain
                linear[i+1] += gain
        nominal += val
        free_min += min(left, right)
        free_max += max(left, right)
    if metric == "mse":
        radius = sum(abs(v)*r for v, r in zip(linear, u, strict=True))
        lo, hi = nominal-radius, nominal+radius
        high = [r if v > 0 else (-r if v < 0 else 0) for v, r in zip(linear, u, strict=True)]
        low = [-v for v in high]
    elif kind == "point":
        lo, hi = free_min, free_max
    else:
        lo = hi = 0
        for i, j in _runs(include):
            upper, high[i:j+1] = _path_max(a[i:j], b[i:j], u[i:j+1])
            lower, low[i:j+1] = _path_max(b[i:j], a[i:j], u[i:j+1])
            lo -= lower
            hi += upper
    if not free_min <= lo <= nominal <= hi <= free_max:
        raise ArithmeticError("failed enclosure of the paired objective")
    return Result(kind, metric, count, tuple(Fraction(x, den) for x in (lo, nominal, hi)),
                  tuple(Fraction(x, scale) for x in low), tuple(Fraction(x, scale) for x in high),
                  (Fraction(free_min, den), Fraction(free_max, den)))


def paired(a, b, y, u=.5, *, edges=None, metric="mae", kind="edge", valid=None):
    """Shared-error extrema. No gap bridging, no independent movement of adjacent edges.

    Point masks apply before the edge mask. Missing active observations are errors.
    A pass with no valid terms is rejected. Results include witnesses for all vertices.
    """
    data = _prepare(a, b, y, kind=kind, edges=edges, valid=valid)
    return _solve(data, u, kind, metric)


def combine(results):
    """Equal weight for exactly three passes with disjoint sets of perturbations."""
    rows = tuple(results)
    if (len(rows) != 3 or any(not isinstance(r.count, int) for r in rows)
            or len({(r.kind, r.metric) for r in rows}) != 1):
        raise ValueError("three unpooled passes of the same kind and metric are required")

    def avg(name):
        return tuple(sum(x)/3 for x in zip(*(getattr(r, name) for r in rows), strict=True))

    return Result(rows[0].kind, rows[0].metric, tuple(r.count for r in rows), avg("exact"),
                  tuple(r.argmin_exact for r in rows), tuple(r.argmax_exact for r in rows),
                  avg("independent_exact"))


@dataclass(frozen=True)
class Critical:
    """Endpoints bound the infimum radius. Strict reversal need not occur at that infimum."""
    nominal_exact: Fraction
    tie_exact: tuple
    reverse_exact: tuple | None
    at_tie_upper: Result
    at_reverse_upper: Result | None

    @property
    def nominal(self):
        return float(self.nominal_exact)

    @property
    def tie(self):
        return _out(self.tie_exact[0], -1), _out(self.tie_exact[1], 1)

    @property
    def reverse(self):
        if self.reverse_exact is None:
            return None
        return _out(self.reverse_exact[0], -1), _out(self.reverse_exact[1], 1)


def _critical(rows, kind, tol):
    eps = rational(tol)
    if eps <= 0:
        raise ValueError("use a positive bisection tolerance")

    def evaluate(radius):
        r = [_solve(data, radius, kind, "mae") for data in rows]
        return r[0] if len(r) == 1 else combine(r)

    base = evaluate(Fraction(0))
    sign = base.exact[1]
    if not sign:
        return Critical(sign, (Fraction(0), Fraction(0)), None, base, None)

    # Fit the losing forecast everywhere, subtracting arbitrary constants within
    # each edge run to minimize the required uniform radius. This reverses a strict sign.
    ceiling = Fraction(0)
    for a, b, mask in rows:
        t = b if sign > 0 else a
        if kind == "point":
            ceiling = max(ceiling, max(map(abs, t)))
        else:
            for i, j in _runs(mask):
                part = t[i:j+1]
                ceiling = max(ceiling, (max(part)-min(part))/2)

    def side(result):
        return result.exact[0] if sign > 0 else -result.exact[2]

    extreme = evaluate(ceiling)
    if side(extreme) >= 0:
        raise ArithmeticError("expected a strict reversal at a constructed finite radius")
    cache = {ceiling: extreme}

    def search(strict):
        lo, hi = Fraction(0), ceiling
        while hi-lo > eps/2:
            mid = (lo+hi)/2
            if mid not in cache:
                cache[mid] = evaluate(mid)
            val = side(cache[mid])
            if val < 0 or (not strict and val == 0):
                hi = mid
            else:
                lo = mid
        return (lo, hi), cache[hi]

    tie, tie_result = search(False)
    reverse, rev_result = search(True)
    return Critical(sign, tie, reverse, tie_result, rev_result)


def critical(a, b, y, *, edges=None, kind="edge", valid=None, tol="0.000001"):
    """One pass. Find first possible tie and infimum radius for strict reversal of MAE."""
    data = _prepare(a, b, y, edges=edges, kind=kind, valid=valid)
    return _critical((data,), kind, tol)


def critical_passes(passes, *, kind="edge", tol="0.000001"):
    """Three dicts with a,b,y and optional edges/valid. One shared radius for all passes."""
    rows = tuple(_prepare(**entry, kind=kind) for entry in passes)
    if len(rows) != 3:
        raise ValueError("three passes required")
    return _critical(rows, kind, tol)
