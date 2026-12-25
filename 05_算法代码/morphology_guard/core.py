"""Exact box guarantees for proposed heights and predeclared linear profiles."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from numbers import Integral

from . import _lp
from .geometry import _index


def _q(v):
    if isinstance(v, Fraction):
        return v
    if isinstance(v, Integral) and not isinstance(v, bool):
        return Fraction(int(v))
    raise TypeError("use integers or Fraction; convert binary64 explicitly")


def _vector(values, n):
    a = tuple(map(_q, values))
    if len(a) != n:
        raise ValueError("length mismatch")
    return a


def _limits(low, high):
    """Admissible signed displacement for truth minus initial in [low, high]."""
    if low > high:
        raise ValueError("empty truth interval")
    return min(0, 2 * high), max(0, 2 * low)


def _dot(d, x):
    return sum((v * x[i] for i, v in d.items()), Fraction(0))


def _row(d, n):
    if not isinstance(d, Mapping):
        raise TypeError("each row must map integer indices to exact coefficients")
    out = {}
    for i, a in d.items():
        i, a = _index(i), _q(a)
        if i >= n:
            raise IndexError("row index outside height vector")
        if a:
            out[i] = a
    return out


@dataclass(frozen=True)
class Result:
    """Signed multipliers are ordered as rows, then slopes. Counts are diagnostic."""

    x: tuple[Fraction, ...]
    dual: tuple[Fraction, ...]
    mode: str
    pivots: int
    variables: int


class _Problem:
    def __init__(self, z, lower, upper, rows, slopes):
        self.z = tuple(map(_q, z))
        n = self.n = len(self.z)
        if not n:
            raise ValueError("empty heights")
        self.lower, self.upper = _vector(lower, n), _vector(upper, n)
        left = [a - b for a, b in zip(self.lower, self.z)]
        right = [a - b for a, b in zip(self.upper, self.z)]
        self.bounds = [_limits(a, b) for a, b in zip(left, right)]
        self.forms = []
        for data in rows:
            d = _row(data, n)
            lo = hi = Fraction(0)
            for i, a in d.items():
                lo += a * (left[i] if a > 0 else right[i])
                hi += a * (right[i] if a > 0 else left[i])
            self.forms.append((d, *_limits(lo, hi)))
        for i, j, bound in slopes:
            i, j, b = _index(i), _index(j), _q(bound)
            if i == j:
                raise ValueError("slope endpoints must differ")
            d = _row({i: -1, j: 1}, n)
            a = self.z[j] - self.z[i]
            if b < abs(a):
                raise ValueError("initial height violates output difference bound")
            self.forms.append((d, -b - a, b - a))
        self.blocks = self._blocks()

    def _blocks(self):
        parent = list(range(self.n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for d, lo, hi in self.forms:
            if lo == hi == 0 and len(d) == 2 and sum(d.values()) == 0:
                i, j = d
                parent[find(i)] = find(j)
        groups = {}
        for i in range(self.n):
            groups.setdefault(find(i), []).append(i)
        return [
            (ids, max(self.bounds[i][0] for i in ids), min(self.bounds[i][1] for i in ids))
            for ids in groups.values()
        ]

    def target(self, mode, proposal):
        if mode == "proposal":
            if proposal is None:
                raise ValueError("missing proposal")
            return _vector(proposal, self.n)
        if proposal is not None:
            raise ValueError("only proposal mode accepts a proposal")
        if mode == "mae":
            return tuple((a + b) / 2 for a, b in zip(self.lower, self.upper))
        if mode == "mobility":
            return None
        raise ValueError("unknown objective")

    def check(self, x):
        delta = [v - w for v, w in zip(_vector(x, self.n), self.z)]
        for i, (a, b) in enumerate(self.bounds):
            if not a <= delta[i] <= b:
                raise ValueError(f"cell {i} outside safety interval")
        values = []
        for k, (d, a, b) in enumerate(self.forms):
            w = _dot(d, delta)
            if not a <= w <= b:
                raise ValueError(f"row or slope {k} outside safety interval")
            values.append(w)
        return delta, values

    def verify(self, result, mode, target):
        # Independent of simplex, segments, grouped columns and pivot history.
        if result.mode != mode:
            raise ValueError("unexpected mode")
        delta, values = self.check(result.x)
        dual = _vector(result.dual, len(self.forms))
        costs = [Fraction(0)] * self.n
        for k, ((d, a, b), value, y) in enumerate(zip(self.forms, values, dual)):
            if (y > 0 and value != b) or (y < 0 and value != a):
                raise ValueError(f"noncomplementary multiplier {k}")
            if y:
                for i, v in d.items():
                    costs[i] += y * v
        for ids, lo, hi in self.blocks:
            if lo == hi:
                continue
            step = delta[ids[0]]
            price = sum(costs[i] for i in ids)
            if target is None:
                left = right = len(ids) if hi else -len(ids)
            else:
                # One-sided derivatives of the concave L1 gain w.r.t. signed step.
                left = sum(1 if result.x[i] <= target[i] else -1 for i in ids)
                right = sum(1 if result.x[i] < target[i] else -1 for i in ids)
            if (step > lo and left < price) or (step < hi and right > price):
                raise ValueError(f"missing optimality at component {ids[0]}")
        return True


def _segments(problem, target, ids, sign, cap):
    """Increasing absolute movement, nonincreasing L1 gain per unit."""
    if target is None:
        yield len(ids), cap
        return
    breaks = Counter(
        min(cap, max(Fraction(0), sign * (target[i] - problem.z[i]))) for i in ids
    )
    breaks.setdefault(cap, 0)
    prev, gain = Fraction(0), len(ids)
    for stop, count in sorted(breaks.items()):
        if stop > prev:
            yield gain, stop - prev
        gain -= 2 * count
        prev = stop


def _reduce(problem, target):
    # Each block has one sign and maximum absolute movement.
    active = []
    block_at = {}
    for ids, lo, hi in problem.blocks:
        if lo == hi:
            continue
        for i in ids:
            block_at[i] = len(active)
        active.append((ids, 1 if hi else -1, hi - lo))
    cols = [[] for _ in active]
    sides = []
    for k, (d, lo, hi) in enumerate(problem.forms):
        row = Counter()
        for i, a in d.items():
            if i in block_at:
                j = block_at[i]
                row[j] += a * active[j][1]
        row = {j: a for j, a in row.items() if a}
        for s, rhs in ((1, hi), (-1, -lo)):
            # No LP row needed if all block movements already respect this side.
            if sum(s * a * active[j][2] for j, a in row.items() if s * a > 0) <= rhs:
                continue
            for j, a in row.items():
                cols[j].append((len(sides), s * a))
            sides.append((k, s, rhs))

    groups = {}
    for j, (ids, sign, cap) in enumerate(active):
        col = tuple(cols[j])
        for gain, size in _segments(problem, target, ids, sign, cap):
            groups.setdefault((gain, col), []).append((j, size))
    return active, sides, groups


def _ideal(q, target):
    # Solve each equal-step component separately. With an even number of
    # targets, use the median interval's nearest point to the initial value.
    delta = [Fraction(0)] * q.n
    for ids, lo, hi in q.blocks:
        if lo == hi:
            continue
        if target is None:
            step = lo or hi
        else:
            ordered = sorted(target[i] - q.z[i] for i in ids)
            a, b = ordered[(len(ids) - 1) // 2], ordered[len(ids) // 2]
            step = max(lo, min(hi, max(a, min(b, Fraction(0)))))
        for i in ids:
            delta[i] = step
    return delta


def _ray(q, delta):
    # All constraints contain 0. Restrict the segment by a single exact factor.
    factor = Fraction(1)
    for d, lo, hi in q.forms:
        v = _dot(d, delta)
        if v < lo:
            factor = min(factor, lo / v)
        elif v > hi:
            factor = min(factor, hi / v)
    return tuple(a + factor * b for a, b in zip(q.z, delta)), factor


def feasible_step(z, lower, upper, rows=(), *, proposal=None, mode="mae", slopes=()):
    """Fast feasible point only. A zero step does not imply forced stasis."""
    q = _Problem(z, lower, upper, rows, slopes)
    x, _ = _ray(q, _ideal(q, q.target(mode, proposal)))
    q.check(x)
    return x


def protect(z, lower, upper, rows=(), *, proposal=None, mode="mae", slopes=(),
            pivot_limit=None):
    """Return one exact optimum; no rounding, randomness or fallback to inaction.

    mode='mae' minimizes worst box MAE, 'proposal' minimizes L1 distance to p,
    'mobility' maximizes total possible absolute movement. Each slope triple
    (i,j,b) additionally requires |x[j]-x[i]| <= b and a feasible baseline z.
    """
    q = _Problem(z, lower, upper, rows, slopes)
    target = q.target(mode, proposal)
    if pivot_limit is not None:
        pivot_limit = _index(pivot_limit)
    ideal, factor = _ray(q, _ideal(q, target))
    if factor == 1:
        result = Result(ideal, (Fraction(0),) * len(q.forms), mode, 0, 0)
        q.verify(result, mode, target)
        return result
    active, sides, groups = _reduce(q, target)
    constraints = [({}, b) for _, _, b in sides]
    scores = []
    for j, ((gain, col), pieces) in enumerate(groups.items()):
        scores.append(gain)
        for k, a in col:
            constraints[k][0][j] = a
        constraints.append(({j: Fraction(1)}, sum(size for _, size in pieces)))
    amounts, prices, count = _lp.solve(scores, constraints, pivot_limit)
    steps = [Fraction(0)] * len(active)
    for qty, pieces in zip(amounts, groups.values()):
        for j, size in pieces:
            take = min(qty, size)
            steps[j] += take
            qty -= take
            if not qty:
                break
    x = list(q.z)
    for step, (ids, sign, _) in zip(steps, active):
        for i in ids:
            x[i] += sign * step
    dual = [Fraction(0)] * len(q.forms)
    for price, (k, s, _) in zip(prices, sides):
        dual[k] += s * price
    result = Result(tuple(x), tuple(dual), mode, count, len(groups))
    q.verify(result, mode, target)
    return result


def verify(result, z, lower, upper, rows=(), *, proposal=None, mode="mae", slopes=()):
    """Check feasibility and global optimality against supplied inputs, or raise."""
    q = _Problem(z, lower, upper, rows, slopes)
    return q.verify(result, mode, q.target(mode, proposal))


def check_feasible(x, z, lower, upper, rows=(), *, slopes=()):
    """Verify primal protection only. Useful after any serialization or quantization."""
    _Problem(z, lower, upper, rows, slopes).check(x)
    return True


def on_grid(x, z, lower, upper, rows=(), *, unit=1, slopes=()):
    """Farthest point on the z-to-x segment on unit*Z. May return z, not an ILP."""
    q = _Problem(z, lower, upper, rows, slopes)
    delta, _ = q.check(x)
    unit = _q(unit)
    if unit <= 0 or any(a % unit for a in q.z):
        raise ValueError("positive grid spacing and grid-aligned baseline required")
    steps = [v / unit for v in delta]
    g = Fraction(gcd(*(v.numerator for v in steps)), lcm(*(v.denominator for v in steps)))
    factor = (g // 1) / g if g else Fraction(0)
    out = tuple(a + factor * b for a, b in zip(q.z, delta))
    q.check(out)
    if any(a % unit for a in out):
        raise ArithmeticError("grid alignment failed")
    return out
