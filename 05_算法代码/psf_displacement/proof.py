"""E018 proof arithmetic. No optimization or floating transcendental functions."""
from fractions import Fraction
from functools import lru_cache
from numbers import Integral, Real
from math import factorial

import numpy as np

D = 2048                         # displacement ticks per grid cell
H = 256                          # support quadrature nodes per grid cell
S = 1 << 30                      # fixed-point kernel
MASS = 1 << 23                   # maximum L1 norm of one integer column
LIMIT = D//2
MAX_LP, MAX_EVAL = 24, 512
VERSION = "E018.displacement.1"
TAIL = Fraction(1, 1 << 56)
BEND = Fraction(9, 32)           # ||K''||_1 / 8 <= 9/32


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(x):
    """Use the exact represented scalar. No rounding of eps or the evidence."""
    require(isinstance(x, Real) and not isinstance(x, bool), "finite real scalar required")
    if isinstance(x, Integral):
        return Fraction(int(x))
    try:
        # R050: Fraction may retain np.int64 numerators and silently wrap
        # a subsequent exact-bound product. Normalize both integers first.
        num,den=x.as_integer_ratio()
        require(isinstance(num,Integral) and isinstance(den,Integral)
                and int(den)>0, "invalid ratio")
        return Fraction(int(num),int(den))
    except (AttributeError, ValueError, OverflowError) as exc:
        raise ValueError("finite real scalar required") from exc


def inputs(y, z, eps):
    try:
        n = len(y)
        require(n == len(z) and 1 <= n <= 17 and n % 2, "expected equal odd lengths 1..17")
        v = tuple(number(x) for row in (y, z) for x in row)
    except TypeError as exc:
        raise ValueError("two one-dimensional sequences required") from exc
    require(len(v) == 2*n, "inconsistent sample count")
    e = number(eps)
    require(e >= 0, "negative error budget")
    return v, e


@lru_cache(maxsize=1)
def kernel():
    """K(k/D) rounded on a clipped Simpson table, absolute error < 1/S.

    The omitted common Simpson factor 1/(6D) cancels in the quotient.
    See README for the complete fixed-point and real-integral error bounds.
    """
    bits = 90
    base = 1 << bits
    t = Fraction(8, 9*(2*D)**2)

    def exponential(x):
        return int(base*sum((-x)**i/factorial(i) for i in range(6)))

    ratio, step = exponential(t), exponential(2*t)
    p = [base]
    for _ in range(16*D):
        p.append((p[-1]*ratio) >> bits)
        ratio = (ratio*step) >> bits
    prefix = [0]
    for j in range(0, 16*D, 2):
        prefix.append(prefix[-1]+p[j]+4*p[j+1]+p[j+2])
    total = 2*prefix[-1]

    def primitive(i):
        value = prefix[min(abs(i), 8*D)]
        return -value if i < 0 else value

    half = []
    for k in range(8*D+D//2+1):
        area = primitive(k+D//2)-primitive(k-D//2)
        half.append((S*area+total//2)//total)
    data = np.asarray(half[:0:-1]+half, dtype=np.int64)
    return np.frombuffer(data.tobytes(), dtype=np.int64)


class Column:
    """A fixed hyperplane with reusable integer translates for either view."""
    def __init__(self, v, eps, c):
        require(type(c) is list and len(c) == len(v) and all(type(k) is int for k in c),
                "integer column with one entry per sample required")
        n = len(v)//2
        m = n//2
        left, right = sum(map(abs, c[:n])), sum(map(abs, c[n:]))
        mass = left+right
        require(0 < mass <= MASS, "invalid column mass")
        radius = m+9
        # Integer node sums over [-radius, radius]. End nodes of the clipped
        # kernel table are zero, even at extreme shift. See the tiling bound.
        self.size = 2*radius*H+1
        self.fixed = np.zeros(self.size, dtype=np.int64)
        self.moving = np.zeros(2*radius*D+D+1, dtype=np.int64)
        values = kernel()
        coarse = values[::D//H]
        for j in range(n):
            if c[j]:
                start = j*H+H//2
                self.fixed[start:start+len(coarse)] += c[j]*coarse
            if c[n+j]:
                start = j*D+D
                self.moving[start:start+len(values)] += c[n+j]*values
        residual = sum(x*k for x, k in zip(v, c))-eps*mass
        spatial = mass*(Fraction(2*radius, S)+TAIL+BEND/(H*H))
        # Shift the integration origin by right/mass times d. Interpolation
        # in d then costs (left*right/mass) instead of the full moving mass.
        self.allowance = (residual-spatial)*S*H
        self.bend = BEND*left*right*S*H/(mass*D*D)
        self.values = {}

    def support(self, tick):
        require(type(tick) is int and -LIMIT <= tick <= LIMIT, "bad displacement tick")
        if tick not in self.values:
            start = LIMIT-tick
            field = self.fixed+self.moving[start:start+self.size*(D//H):D//H]
            np.maximum(field, 0, out=field)
            self.values[tick] = int(field.sum(dtype=np.int64))
        return self.values[tick]

    def proves(self, a, b):
        """Strict separation at every displacement in the closed interval."""
        return max(self.support(a), self.support(b))+self.bend*(a-b)**2 < self.allowance


def result(segments):
    """Return the conservative closed hull of the remaining domain."""
    lo, hi = -LIMIT, LIMIT
    for a, b in sorted(segments):
        if a <= lo:
            lo = max(lo, b)
        if b == LIMIT:
            hi = min(hi, a)
    for a, b in sorted(segments, reverse=True):
        if b >= hi:
            hi = min(hi, a)
    if lo >= hi:
        return "conflict", [-.5, .5]
    return ("unknown" if (lo, hi) == (-LIMIT, LIMIT) else "bounded"), [lo/D, hi/D]


def verify(y, z, eps, certificate):
    """Recompute the hull from integer columns or raise ValueError. No LP."""
    v, e = inputs(y, z, eps)
    require(type(certificate) is dict and certificate.get("version") == VERSION, "wrong version")
    cuts = certificate.get("cuts")
    require(type(cuts) is list and len(cuts) <= MAX_LP, "invalid column count")
    count = 0
    segments = []
    for cut in cuts:
        require(type(cut) is dict and "column" in cut, "missing column")
        nodes = cut.get("ticks")
        require(type(nodes) is list and 2 <= len(nodes) <= MAX_EVAL
                and all(type(k) is int and -LIMIT <= k <= LIMIT for k in nodes)
                and all(a < b for a, b in zip(nodes, nodes[1:])), "invalid partition")
        count += len(nodes)
        require(count <= MAX_EVAL, "oversized proof")
        plane = Column(v, e, cut["column"])
        require(all(plane.proves(a, b) for a, b in zip(nodes, nodes[1:])), "unproved cut")
        segments.append((nodes[0], nodes[-1]))
    status, hull = result(segments)
    require(certificate.get("status") == status and certificate.get("interval") == hull,
            "incorrect reported hull")
    return tuple(hull)
