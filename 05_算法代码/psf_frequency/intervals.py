"""Tiny directed integer intervals used only for PF01 sign checks."""
from fractions import Fraction
from math import factorial


UNIT = 10**27


class Box:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        if not isinstance(lo, int) or not isinstance(hi, int) or lo > hi:
            raise ValueError((lo, hi))
        self.lo = lo
        self.hi = hi

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __add__(self, other):
        other = box(other)
        return Box(self.lo+other.lo, self.hi+other.hi)

    __radd__ = __add__

    def __sub__(self, other):
        return self+(-box(other))

    def __rsub__(self, other):
        return -self+box(other)

    def __mul__(self, other):
        other = box(other)
        products = (self.lo*other.lo, self.hi*other.lo,
                    self.lo*other.hi, self.hi*other.hi)
        return Box(min(products)//UNIT, -(-max(products)//UNIT))

    __rmul__ = __mul__

    def __truediv__(self, other):
        d = box(other)
        if d.lo <= 0:
            raise ArithmeticError("positive denominator required")
        return self*Box((UNIT**2)//d.hi, -(-(UNIT**2)//d.lo))

    def as_text(self):
        def exact(n):
            whole, frac = divmod(abs(n), UNIT)
            return ("-" if n < 0 else "")+f"{whole}.{frac:027d}"
        return [exact(self.lo), exact(self.hi)]


def box(x):
    if isinstance(x, Box):
        return x
    n, d = Fraction(x).as_integer_ratio()
    return Box(n*UNIT//d, -(-n*UNIT//d))


def span(a, b):
    return Box(box(a).lo, box(b).hi)


def atan_inv(q):
    # Alternating series, endpoints are the partial sums of lengths 24 and 25.
    a = sum(Fraction((-1)**k, (2*k+1)*q**(2*k+1)) for k in range(24))
    return span(a, a+Fraction(1, 49*q**49))


PI = 16*atan_inv(5)-4*atan_inv(239)
TAU = 2*PI


def sincos(cycles):
    """Outward enclosures with a single quadrant for a short interval."""
    v = box(cycles)
    k = (v.lo+v.hi+UNIT//4)//(UNIT//2)
    x = TAU*(v-Fraction(k, 4))
    if max(abs(x.lo), abs(x.hi)) > UNIT:
        raise ValueError("sincos split required")
    neg_sq = -x*x
    sine, cosine = box(0), box(0)
    for j in range(13, -1, -1):
        sine = sine*neg_sq + Fraction(1, factorial(2*j+1))
        cosine = cosine*neg_sq + Fraction(1, factorial(2*j))
    sine = sine*x+span(-1, 1)/factorial(28)
    cosine = cosine+span(-1, 1)/factorial(27)
    return ((sine, cosine), (cosine, -sine), (-sine, -cosine), (-cosine, sine))[k % 4]


def decay(x):
    """exp(-x) for x in [0,32]."""
    v = box(x)/32
    if v.lo < 0 or v.hi > UNIT:
        raise ValueError("exp argument out of range")
    total = box(0)
    for k in range(26, -1, -1):
        total = 1-v*total/(k+1)
    total += span(-1, 1)/factorial(27)
    for _ in range(5):
        total = total*total
    return total
