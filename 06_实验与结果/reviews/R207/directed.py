"""R207. Outward fixed-point arithmetic. Only the four printed k=0 directions enter."""
from fractions import Fraction
from math import isqrt

P = 20
S = 10**P


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def show(k):
    i, r = divmod(abs(k), S)
    return ("-" if k < 0 else "") + f"{i}.{r:0{P}d}"


def hull(*xs):
    return I.raw(min(x.lo for x in xs), max(x.hi for x in xs))


def wrap(x):
    return x if isinstance(x, I) else I(x)


def exp_minus_raw(k):
    """e^(-k/S), 22nd Taylor polynomial. 1/23! < 1/S."""
    require(0 <= k <= S, "decay outside [0,1]")
    lo = hi = S
    for j in range(22, 0, -1):
        lo, hi = S + (-hi*k)//(j*S), S - (lo*k)//(j*S)
    return lo-1, hi+1


def log_raw(k):
    """2 atanh((k-S)/(k+S)), through degree 49. Remainder < 1/S."""
    require(S//2 <= k <= 2*S, "log outside [1/2,2]")
    x = I.raw(abs(k-S)*S//(k+S), -(-abs(k-S)*S//(k+S)))
    v = x.sq()
    acc = I(0)
    for j in range(49, 0, -2):
        acc = acc*v + I(1)/j
    y = 2*x*acc
    if k < S:
        y = -y
    return y.lo-1, y.hi+1


class I:
    __slots__ = ("lo", "hi")

    def __init__(self, x):
        require(type(x) in (str, int), "only exact inputs")
        f = Fraction(x)*S
        self.lo = f.numerator//f.denominator
        self.hi = -((-f.numerator)//f.denominator)

    @classmethod
    def raw(cls, lo, hi):
        require(lo <= hi, "empty enclosure")
        t = cls.__new__(cls)
        t.lo, t.hi = lo, hi
        return t

    @classmethod
    def box(cls, a, b):
        return cls.raw(wrap(a).lo, wrap(b).hi)

    def ends(self):
        return [show(self.lo), show(self.hi)]

    def __add__(self, other):
        t = wrap(other)
        return I.raw(self.lo+t.lo, self.hi+t.hi)

    __radd__ = __add__

    def __neg__(self):
        return I.raw(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-wrap(other))

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if type(other) is int:
            a, b = self.lo*other, self.hi*other
            return I.raw(min(a, b), max(a, b))
        t = wrap(other)
        products = (self.lo*t.lo, self.lo*t.hi, self.hi*t.lo, self.hi*t.hi)
        return I.raw(min(products)//S, -(-max(products)//S))

    __rmul__ = __mul__

    def __truediv__(self, other):
        if type(other) is int and other > 0:
            return I.raw(self.lo//other, -(-self.hi//other))
        t = wrap(other)
        require(t.lo > 0, "denominator")
        return self*I.raw(S*S//t.hi, -(-S*S//t.lo))

    def __rtruediv__(self, other):
        return wrap(other)/self

    def abs(self):
        a, b = abs(self.lo), abs(self.hi)
        return I.raw(0 if self.lo <= 0 <= self.hi else min(a, b), max(a, b))

    def sq(self):
        x = self.abs()
        return I.raw(x.lo*x.lo//S, -(-x.hi*x.hi//S))

    def sqrt(self):
        require(self.lo >= 0, "sqrt")
        return I.raw(isqrt(self.lo*S), isqrt(self.hi*S)+1)

    def decay(self):
        return I.raw(exp_minus_raw(self.hi)[0], exp_minus_raw(self.lo)[1])

    def log(self):
        return I.raw(log_raw(self.lo)[0], log_raw(self.hi)[1])


def add(a, b):
    return tuple(x+y for x, y in zip(a, b, strict=True))


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def mul(c, a):
    return tuple(x*c for x in a)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def norm(a):
    return sum(x.sq() for x in a).sqrt()


def unit(*v):
    p = tuple(wrap(x) for x in v)
    return mul(1/norm(p), p)


def slope(v):
    return mul(1/v[2], v[:2])


# Exact decimal inputs, 04_月球数据/ratio_geometry/vectors.json, k=0, views 1,2.
SUN = (unit(".432726467623967", ".710621891590593", ".554765113728225"),
       unit(".400778729436083", ".721934099929068", ".564081169151395"))
VIEW = (unit(".356095814741958", "-.0211237861529046", ".934210659531258"),
        unit("-.375540205413202", ".014266345514079", ".926696296261015"))
A = tuple(map(slope, VIEW))
D = tuple(s[2]+v[2] for s, v in zip(SUN, VIEW))
BASE = sub(A[0], A[1])
MID = mul(I(".5"), add(*A))
E = unit(*BASE)
N = (-E[1], E[0])
R = I(".5").decay()/16
AXIS = unit(0, 63, -77)
ORTHO = (I(0), -AXIS[2], AXIS[1])


def lamp(index, b):
    d = dot(AXIS, SUN[index])
    a = (1-b.sq()-d.sq()).sqrt()
    return add((-b, I(0), I(0)), add(mul(d, AXIS), mul(a, ORTHO)))


def basics():
    require(0 < R.lo and R.hi < I(".038").lo, "slope")
    require(max(norm(a).hi for a in A) < I(".41").lo, "old views")
    require(D[1].lo > D[0].hi > S, "ordered normalizers")
    require(min(v[2].lo for v in VIEW+SUN) > R.hi, "old visibility")
    for i in range(2):
        require(dot(AXIS, SUN[i]).lo > 0, "positive axis component")
        require(lamp(i, I(".82"))[2].hi < I(".35").lo, "endpoint")
