"""R131. Closed-band lower bounds. All quantities are integers or outward intervals."""
from dataclasses import dataclass
from functools import lru_cache
from math import lcm

S = 10**30
H = 2**16


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def up(a, b):
    return -((-a)//b)


@dataclass(frozen=True, slots=True)
class Box:
    """Closed interval [lo/S, hi/S]."""

    lo: int
    hi: int

    def __post_init__(self):
        need(type(self.lo) is type(self.hi) is int and self.lo <= self.hi, "endpoints")

    def __add__(self, other):
        return Box(self.lo+other.lo, self.hi+other.hi)

    def __sub__(self, other):
        return Box(self.lo-other.hi, self.hi-other.lo)

    def scale(self, a, b=1):
        need(b > 0, "scale")
        x, y = self.lo*a, self.hi*a
        return Box(min(x, y)//b, up(max(x, y), b))

    def __abs__(self):
        return Box(max(self.lo, -self.hi, 0), max(abs(self.lo), abs(self.hi)))

    def positive(self):
        return Box(max(0, self.lo), max(0, self.hi))

    def ratio(self, other):
        need(self.lo >= 0 and other.lo > 0, "positive quotient")
        return Box((self.lo*S)//other.hi, up(self.hi*S, other.lo))


ZERO, ONE = Box(0, 0), Box(S, S)


def atan_inverse(q):
    """Alternating arctangent sum, 28 and 29 terms."""
    total = ZERO
    for i in range(28):
        total += ONE.scale((-1)**i, (2*i+1)*q**(2*i+1))
    return Box(total.lo, total.hi+up(S, 57*q**57))


PI = atan_inverse(5).scale(16)-atan_inverse(239).scale(4)


def log_unit(a, b):
    """log(a/b), 1 <= a/b <= 2, via 35 terms of twice atanh."""
    need(0 < b <= a <= 2*b, "log range")
    p, q = a-b, a+b
    z = ONE.scale(p, q)
    total = ZERO
    for i in range(35):
        total += z.scale(2, 2*i+1)
        z = z.scale(p*p, q*q)
    return Box(total.lo, total.hi+up(9*z.hi, 4*71))


LN2 = log_unit(2, 1)
_half = [0]
for _i in range(H):
    _half.append(_half[-1]+(2*S)//(2*_i+1))


@lru_cache(maxsize=32768)
def U(n):
    """Half-grid reciprocal prefix of length n, no divergent tails evaluated."""
    need(type(n) is int and n >= 0, "prefix")
    if n <= H:
        return Box(_half[n], _half[n]+n)
    # Sum of convex-midpoint errors on [H,n] bounded by sum_{i>=H} 1/(12 i^3).
    t = n.bit_length()-1
    integral = LN2.scale(t-(H.bit_length()-1))+log_unit(n, 1 << t)
    return U(H)+integral-Box(0, up(S*(H+2), 24*H**3))


def prefix(m, n):
    return U(m)+U(m+1)-U(abs(n-m))-U(n+m+1)


def weights(ms):
    need(len(ms) >= 2 and ms[0] == 0 and all(type(j) is int and j >= 0 for j in ms)
         and all(i < j for i, j in zip(ms, ms[1:])), "nodes")
    den = []
    for i in ms:
        v = 1
        for j in ms:
            if j != i:
                v *= (i-j)*(i+j+1)
        den.append(v)
    common = lcm(*den)
    w = [common//q for q in den]
    need(sum(w) == 0 and all(w), "weights")
    return w


def multi_parts(R, ms):
    """Return integer-scaled weights, numerator and exact-tail enclosure (3)."""
    w = weights(ms)
    need(R >= ms[-1], "window")
    current = ZERO
    numerator = ZERO
    for n in [*ms[1:], R]:
        nxt = sum((prefix(m, n).scale(v) for m, v in zip(ms, w)), ZERO)
        numerator += abs(nxt-current)
        current = nxt
    tail = abs(sum(((U(R-m)+U(R+m+1)).scale(v) for m, v in zip(ms, w)), ZERO))
    return w, numerator, tail


def multi(R, ms):
    w, num, tail = multi_parts(R, ms)
    return num.ratio(PI.scale(sum(map(abs, w)))+tail)


def old_parts(R, j):
    need(1 <= j <= R, "old pair")
    V = (U(j)+U(j+1)).scale(3)-U(2*j+1).scale(2)-ONE.scale(2)
    T = (U(R)+U(R+1)-U(R-j)-U(R+j+1)).positive()
    return V, T


def old(R, j):
    v, t = old_parts(R, j)
    return (v-t).positive().ratio(PI.scale(2)+t)


def slope(R, j):
    """Positive numerator and denominator of r_j = Delta V / Delta T."""
    h = j+1
    # 3/(h^2-1/4) - 1/(h^2-1/16), multiplied by ((R+.5)^2-h^2).
    a, b = 4*h*h-1, 16*h*h-1
    return (3*b-4*a)*((2*R+1)**2-4*h*h), a*b


def old_best(R):
    """j is a witness, not necessarily the exact optimiser when the tangent exit is used."""
    need(type(R) is int and R >= 1, "positive R")
    lo, hi = 1, R
    while lo < hi:
        j = (lo+hi)//2
        u, v = slope(R, j)
        total, tail = old_parts(R, j)
        delta = (total+PI.scale(2)).scale(v)-(tail+PI.scale(2)).scale(u)
        if delta.hi < 0:
            lo = j+1
        elif delta.lo > 0:
            hi = j
        else:
            top = ONE.scale(u, v)+delta.positive().scale(1, v).ratio(PI.scale(2))-ONE
            return j, Box(old(R, j).lo, top.hi), "tangent"
    return lo, old(R, lo), "peak"


def bl_product(R, ms, i):
    """Upper envelope of paired disk factors for a fixed evaluation site."""
    A2 = (2*R+1)**2
    X = (2*ms[i]+1)**2
    p = q = 1
    for j, m in enumerate(ms):
        if i != j:
            Y = (2*m+1)**2
            p *= A2*abs(X-Y)
            q *= A2*A2-X*Y
    need(0 < p < q, "disk")
    return p, q


def square(R, k, ell):
    """(8) for the shorter alternating array. Both cases always taken into account."""
    N = (k+1)*ell
    need(k >= 1 and ell >= 1 and N <= R, "support")
    ms = [j*ell for j in range(k+1)]
    boundary = (U(R)-U(R-N)-U(R+N+1)+U(R+1)).positive()
    beta = ONE+ONE.scale(2, (1 << min(6*R+3, 150))-1)
    peaks, residues = [], []
    for j, m in enumerate(ms):
        val = ZERO
        prev = ZERO
        for i, h in enumerate([*ms[1:], N]):
            cur = prefix(m, h)
            val += (cur-prev).scale((-1)**i)
            prev = cur
        need(val.scale((-1)**(j+1)).lo > 0, "alternation not certified")
        mag = abs(val)
        peaks.append(mag)
        p, q = bl_product(R, ms, j)
        residues.append((mag-boundary.scale(p, q)).positive().ratio(ONE+beta.scale(p, q)))
    return Box(*(min(min(getattr(v, attr) for v in peaks), max(getattr(v, attr) for v in residues))
                 for attr in ("lo", "hi"))).ratio(PI)
