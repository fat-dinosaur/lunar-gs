"""BI01 exact box integral bounds. Standard library only, code errors in counts."""
from fractions import Fraction as F
from operator import index
from numbers import Integral
from typing import NamedTuple

Q = 4096
TAPS = (1, 6, 1)
WIDTHS = (1, 2, 4, 8)


def _ints(seq):
    seq = tuple(seq)
    if any(not isinstance(x, Integral) or isinstance(x, bool) for x in seq):
        raise ValueError("integer coefficients required")
    return tuple(map(int, seq))


def validate(y, taps, error):
    y, taps = _ints(y), _ints(taps)
    if not y or min(y) < 0 or max(y) > Q:
        raise ValueError("expected integer codes in [0,4096]")
    if len(taps) != 3 or sum(taps) <= 0:
        raise ValueError("expected three integer taps with positive sum")
    if not isinstance(error, (Integral, F)) or isinstance(error, bool) or error < 0:
        raise ValueError("use a nonnegative integer or Fraction for the code error")
    return y, taps, F(error)


def mix(codes, taps=TAPS):
    return tuple(sum(a*z for a, z in zip(taps, codes[i:i+3]))
                 for i in range(len(codes)-2))


def adjoint(u, taps=TAPS):
    out = [0]*(len(u)+2)
    for i, v in enumerate(u):
        for j, a in enumerate(taps):
            out[i+j] += v*a
    return out


def upper(y, d, u, error=1, taps=TAPS):
    """Arbitrary dual certificate for d dot x; d includes both guards."""
    y, taps, error = validate(y, taps, error)
    if len(d) != len(y)+2 or len(u) != len(y):
        raise ValueError("wrong certificate size")
    q = sum(taps)
    v = sum(t*k + error*abs(t) for t, k in zip(map(F, u), y))
    residual = [F(a)-b for a, b in zip(d, adjoint(tuple(map(F, u)), taps))]
    return q*v/Q + sum(max(0, c) for c in residual)


class _Dictionary:
    """Integer simplex, x_basic=(rhs-A*x_nonbasic)/den. Last column is rhs."""
    def __init__(self, rows):
        n = len(rows[0])-1
        self.n = n
        self.rows = rows
        self.basic = list(range(n, n+len(rows)))
        self.non = list(range(n))
        self.den = 1
        self.pivots = 0

    def pivot(self, i, j):
        rows, h = self.rows, self.den
        old = rows[i]
        p = old[j]
        new = abs(p)
        sign = 1 if p > 0 else -1
        pivot = old.copy() if p > 0 else [-a for a in old]
        for k, row in enumerate(rows):
            if i == k:
                continue
            t = row[j]
            if t:
                work = [(new*a-t*b)//h for a, b in zip(row, pivot)]
                work[j] = -t*sign
                rows[k] = work
            elif new != h:
                rows[k] = [a*new//h for a in row]
        pivot[j] = sign*h
        rows[i] = pivot
        self.basic[i], self.non[j] = self.non[j], self.basic[i]
        self.den = new
        self.pivots += 1

    def slacks(self, coeffs):
        out = [F(0)]*len(self.basic)
        for a, k in zip(coeffs, self.non):
            if k >= self.n:
                out[k-self.n] = F(a, self.den)
        return out

    def feasible(self):
        # Dual simplex for the identically zero objective, Bland's order.
        while True:
            i = min((i for i, row in enumerate(self.rows) if row[-1] < 0),
                    key=self.basic.__getitem__, default=None)
            if i is None:
                return None
            row = self.rows[i]
            j = min((j for j in range(self.n) if row[j] < 0),
                    key=self.non.__getitem__, default=None)
            if j is None:
                cert = self.slacks(row)
                if self.basic[i] >= self.n:
                    cert[self.basic[i]-self.n] = F(1)
                return cert
            self.pivot(i, j)

    def maximize(self, cost):
        c = list(cost)+[0]*len(self.basic)
        while True:
            gain = [self.den*c[v] for v in self.non]
            for v, row in zip(self.basic, self.rows):
                if c[v]:
                    gain = [a-c[v]*b for a, b in zip(gain, row)]
            j = min((j for j, g in enumerate(gain) if g > 0),
                    key=self.non.__getitem__, default=None)
            if j is None:
                point = [F(0)]*self.n
                for v, row in zip(self.basic, self.rows):
                    if v < self.n:
                        point[v] = F(row[-1], self.den)
                return point, self.slacks([-g for g in gain])
            i = None
            for k, row in enumerate(self.rows):
                if row[j] <= 0:
                    continue
                if i is not None:
                    other = self.rows[i]
                    d = row[-1]*other[j]-other[-1]*row[j]
                    if d > 0 or (d == 0 and self.basic[k] >= self.basic[i]):
                        continue
                i = k
            if i is None:
                raise ArithmeticError("unexpected unbounded objective")
            self.pivot(i, j)


def _program(y, taps, error, minimize_error=False):
    n, s = len(y), sum(taps)
    p, q = error.numerator, error.denominator
    rows = []
    for sign in (1, -1):
        for i, value in enumerate(y):
            row = [0]*(n+2)
            row[i:i+3] = [sign*q*a for a in taps]
            if minimize_error:
                row.append(-s)
            rows.append(row+[s*(sign*q*value+p)])
    for i in range(n+2):
        row = [0]*(n+2+int(minimize_error))
        row[i] = 1
        rows.append(row+[Q])
    return _Dictionary(rows)


def _dual(lam, n, q):
    return tuple(q*(lam[i]-lam[n+i]) for i in range(n))


class Support(NamedTuple):
    value: F
    boxes: tuple  # unit brightness, includes two exterior boxes
    dual: tuple   # upper certificate for the signed objective used


def minimum_error(y, taps=TAPS):
    """Exact minimum feasible per-reading error, in codes. No clipping model."""
    y, taps, zero = validate(y, taps, 0)
    n = len(y)
    lp = _program(y, taps, zero, True)
    if lp.feasible() is not None:
        raise ArithmeticError("unexpected infeasible distance problem")
    z, lam = lp.maximize([0]*(n+2)+[-1])
    e, u = z[-1], _dual(lam, n, 1)
    if (not all(0 <= a <= Q for a in z[:-1])
            or max(abs(F(v, sum(taps))-b) for v, b in zip(mix(z[:-1], taps), y)) != e
            or upper(y, [0]*(n+2), u, e, taps) != 0 or (e and not any(u))):
        raise ArithmeticError("distance certificate failed")
    return e


class ExactLine:
    """Reuse the primal basis across support queries. Empty input has no extrema."""
    def __init__(self, y, error=1, taps=TAPS):
        self.y, self.taps, self.error = validate(y, taps, error)
        self.n = len(self.y)
        self._lp = _program(self.y, self.taps, self.error)
        lam = self._lp.feasible()
        self.feasible = lam is None
        self.separation = None
        if not self.feasible:
            u = _dual(lam, self.n, self.error.denominator)
            if upper(self.y, [0]*(self.n+2), u, self.error, self.taps) >= 0:
                raise ArithmeticError("invalid emptiness certificate")
            self.separation = u

    def support(self, d):
        """Integer signed coefficients, including both exterior boxes."""
        if not self.feasible:
            raise ValueError("empty feasible set")
        d = _ints(d)
        if len(d) != self.n+2:
            raise ValueError("expected n+2 objective coefficients")
        z, lam = self._lp.maximize(d)
        boxes = tuple(a/Q for a in z)
        value = sum(a*b for a, b in zip(d, boxes) if a)
        u = _dual(lam, self.n, self.error.denominator)
        return Support(F(value), boxes, u)

    def verify(self, d, cert):
        x = cert.boxes
        if len(x) != self.n+2 or not all(0 <= a <= 1 for a in x):
            return False
        valid = all(abs(Q*v/sum(self.taps)-y) <= self.error
                    for v, y in zip(mix(x, self.taps), self.y))
        return (valid and sum(a*b for a, b in zip(d, x)) == cert.value
                == upper(self.y, d, cert.dual, self.error, self.taps))

    def interval(self, start, width=1, *, audit=False):
        start, width = index(start), index(width)
        if not (0 <= start and width >= 1 and start+width <= self.n):
            raise ValueError("invalid target interval")
        d = [0]*(self.n+2)
        d[start+1:start+1+width] = [1]*width
        neg = [-a for a in d]
        hi = self.support(d)
        lo = self.support(neg)
        if audit and not (self.verify(d, hi) and self.verify(neg, lo)):
            raise ArithmeticError("support certificate failed")
        return -lo.value, hi.value

    def all_bounds(self, *, audit=False):
        if not self.feasible:
            raise ValueError("empty feasible set")
        out = {}
        for k in WIDTHS:
            if k > self.n:
                continue
            pairs = [[None, None] for _ in range(self.n-k+1)]
            # A two-slot stride preserves the alternating signs in both tails.
            for parity, sign in ((0, 1), (1, -1), (1, 1), (0, -1)):
                for i in range(parity, len(pairs), 2):
                    d = [0]*(self.n+2)
                    d[i+1:i+k+1] = [sign]*k
                    cert = self.support(d)
                    if audit and not self.verify(d, cert):
                        raise ArithmeticError("support certificate failed")
                    pairs[i][int(sign > 0)] = sign*cert.value
            out[k] = list(map(tuple, pairs))
        return out
