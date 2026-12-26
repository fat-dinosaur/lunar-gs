"""Outer sets of real heights, using only integer operations for exclusion."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import ceil, floor, lcm
from numbers import Integral

import numpy as np

T = 256                  # height ticks per metre, a dyadic grid
Q = 4096                 # full-scale brightness code
SCALES = (1, 2, 4, 8)


def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, str, F)):
        raise TypeError("camera inputs must be exact integers, strings or Fractions")
    q = F(value)
    return F(int(q.numerator), int(q.denominator))


def _affine(terms, bias, up):
    """Round a rational affine form with checked int64 intermediates."""
    den = lcm(bias.denominator, *(k.denominator for k, _ in terms))
    coeff = [(int(k*den), v) for k, v in terms]
    base = int(bias*den)
    cost = abs(base)+sum(abs(k)*max(1, int(abs(v).max(initial=0))) for k, v in coeff)
    if max(cost, den) >= 2**57:
        raise OverflowError("exact integer budget exceeded")
    value = base+sum(k*v for k, v in coeff)
    return -((-value)//den) if up else value//den


def _spans(n, lengths):
    first = np.concatenate([np.arange(n-w+1, dtype=np.int64) for w in lengths])
    width = np.concatenate([np.full(n-w+1, w, dtype=np.int64) for w in lengths])
    return first, first+width, width


def _groups(low, high, spans):
    start, stop, width = spans

    def sums(codes):
        prefix = np.pad(np.cumsum(codes, dtype=np.int64), (1, 0))
        return prefix[stop]-prefix[start]

    return sums(high), width*Q-sums(low)


class _Direction:
    def __init__(self, a, b, slope, g, shift_a, shift_b, spans):
        self.a, self.b, self.g = a, b, g
        self.da, self.db = shift_a, shift_b
        self.pair = (-slope, slope)
        k = [(1+b*p)/(1+a*p) for p in self.pair]
        self.m, self.M = min(k), max(k)
        if any(max(v.numerator, v.denominator) > 100000 for v in k):
            raise OverflowError("camera ratio exceeds exact budget")
        # n <= 512, Q = 4096. Max product below 2^56 for even the
        # unsimplified inequalities involving two ratio denominators.
        first, stop, width = spans
        self.l, self.r = 2*first-1, 2*stop-1
        self.limit_a = (self.m.numerator*width*Q*self.M.denominator-1)//self.m.denominator
        self.limit_b = width*Q*self.M.denominator-1

    def forbidden(self, src, dst):
        bright, deficit = src
        other, loss = dst
        m, n = self.M.numerator, self.M.denominator
        # Minimum of the two upper bounds in units g / (Q*n).
        error = np.minimum((m*bright)[:, None]+n*loss, (m*deficit)[:, None]+n*other)
        i, j = np.nonzero((error <= self.limit_a[:, None]) & (error <= self.limit_b))
        e = error[i, j]
        a, b, g = self.a, self.b, self.g

        def endpoint(p, left):
            u = (1+a*p)*T/(b-a)
            v = (1+b*p)*T/(b-a)
            sign = 1 if left else -1
            first = self.l[j] if left else self.r[j]
            second = self.r[i] if left else self.l[i]
            return _affine([(u*g/2, first), (-v*g/2, second), (sign*u*g/(Q*n), e)],
                           sign*(u*self.db+v*self.da), up=left == (b > a))

        return tuple(endpoint(p, left) for p in self.pair for left in (b > a, b < a))


def _remaining(lower, upper, cap):
    """Complement of open intervals in [-cap,cap]. Even slots are points."""
    valid = (lower < upper) & (lower < cap) & (upper > -cap)
    if not valid.any():
        return [(-cap, cap)]
    size = 4*cap+1
    start = np.maximum(0, 2*(lower[valid]+cap)+1)
    stop = np.minimum(size, 2*(upper[valid]+cap))
    events = np.bincount(start, minlength=size+1)-np.bincount(stop, minlength=size+1)
    good = np.cumsum(events[:-1]) == 0
    ends = np.flatnonzero(np.diff(good, prepend=False, append=False))
    return [(int(i//2)-cap, int((j-1)//2)-cap) for i, j in ends.reshape(-1, 2)]


def _intersect(here, neighbor, increment):
    """Intersection with a union of expanded neighboring closed intervals."""
    out = []
    i = j = 0
    while i < len(here) and j < len(neighbor):
        a, b = here[i]
        c, d = neighbor[j]
        lo, hi = max(a, c-increment), min(b, d+increment)
        if lo <= hi:
            if out and lo <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], hi))
            else:
                out.append((lo, hi))
        if b < d+increment:
            i += 1
        else:
            j += 1
    return out


@dataclass(frozen=True)
class Outer:
    # rows[y][x] is a tuple of disjoint closed intervals, endpoints in ticks.
    rows: tuple

    @property
    def empty(self):
        return any(not point for row in self.rows for point in row)

    def envelope_m(self):
        lo = [[p[0][0] if p else np.nan for p in row] for row in self.rows]
        hi = [[p[-1][-1] if p else np.nan for p in row] for row in self.rows]
        return np.asarray(lo)/T, np.asarray(hi)/T


def propagate(outer, *, slope="1/4", gsd_m=1):
    bound, g = _q(slope), _q(gsd_m)
    if bound < 0 or g <= 0:
        raise ValueError("invalid slope or spacing")
    increment = ceil(bound*g*T)
    rows = []
    for row in outer.rows:
        sets = list(row)
        for i in range(1, len(row)):
            sets[i] = _intersect(sets[i], sets[i-1], increment)
        for i in range(len(row)-2, -1, -1):
            sets[i] = _intersect(sets[i], sets[i+1], increment)
        rows.append(tuple(tuple(p) for p in sets))
    return Outer(tuple(rows))


def scan(low, high, *, slopes=("-1/2", "1/2"), slope="1/4", gsd_m=1,
         shift_m=(0, 0), cap_m=4, scales=SCALES, linked=True):
    """Two [2, rows, columns] integer arrays of lower/upper box mean codes.

    U_i=x+slopes[i]*h+d_i; abs(d_i)<=shift_m[i]. No vertical displacement.
    Return necessary outer sets only. No implication of model existence.
    """
    low, high = np.asarray(low), np.asarray(high)
    if (low.ndim != 3 or low.shape != high.shape or low.shape[0] != 2
            or low.shape[1] < 1 or not 1 <= low.shape[2] <= 512
            or low.dtype.kind not in "iu" or high.dtype.kind not in "iu"
            or low.min() < 0 or low.max() > Q or high.min() < 0 or high.max() > Q
            or np.any(low > high)):
        raise ValueError("require paired integer intervals in [0,4096]")
    a, b = map(_q, slopes)
    da, db = map(_q, shift_m)
    L, g, cap = _q(slope), _q(gsd_m), _q(cap_m)*T
    n = low.shape[2]
    if (cap.denominator != 1 or not 0 <= cap <= 32768 or min(L, da, db) < 0
            or g <= 0 or max(abs(a), abs(b))*L >= 1):
        raise ValueError("invalid height prior, slope, spacing, shift or folding projection")
    if L*g*T*n >= 2**55:
        raise OverflowError("ground slope offset exceeds exact budget")
    cap = int(cap)
    lengths = sorted(set(scales))
    if not lengths or any(not isinstance(k, Integral) or k <= 0 for k in lengths):
        raise ValueError("positive integral scales required")
    if min(lengths) > n:
        raise ValueError("no scale fits the row")
    spans = _spans(n, [int(k) for k in lengths if k <= n])
    if a == b:
        return Outer(tuple(tuple(((-cap, cap),) for _ in range(n)) for _ in range(low.shape[1])))
    ab = _Direction(a, b, L, g, da, db, spans)
    ba = _Direction(b, a, L, g, db, da, spans)
    shifts = [(ceil(-L*g*T*x), floor(-L*g*T*x), ceil(L*g*T*x), floor(L*g*T*x))
              for x in range(n)]
    rows = []
    for y in range(low.shape[1]):
        v, w = [_groups(low[k, y], high[k, y], spans) for k in range(2)]
        l0, u0, l1, u1 = (np.concatenate(pair) for pair in
                          zip(ab.forbidden(v, w), ba.forbidden(w, v)))
        row = []
        for dl, du, el, eu in shifts:
            lower = np.maximum(l0+dl, l1+el)
            upper = np.minimum(u0+du, u1+eu)
            row.append(tuple(_remaining(lower, upper, cap)))
        rows.append(tuple(row))
    result = Outer(tuple(rows))
    return propagate(result, slope=L, gsd_m=g) if linked else result


def shorten(outer, initial_m, candidate_m, *, verified_nonempty=False):
    """Keep, cap or accept the GS proposal. No step without a nonempty model."""
    lo, hi = outer.envelope_m()
    z, c = np.asarray(initial_m), np.asarray(candidate_m)
    if (z.shape != lo.shape or c.shape != lo.shape or not np.isfinite(z).all()
            or any(v.dtype.kind != "f" or v.dtype.itemsize > 8 for v in (z, c))):
        raise ValueError("finite floating point init and matching floating point candidate required")
    z, c = z.astype(float), c.astype(float)
    if not isinstance(verified_nonempty, bool):
        raise TypeError("explicit Boolean required")
    if outer.empty or not verified_nonempty:
        return z.copy()
    valid = np.isfinite(c)
    return np.where(valid & (lo > z) & (c > z), np.minimum(c, lo),
                    np.where(valid & (hi < z) & (c < z), np.maximum(c, hi), z))
