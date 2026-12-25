"""定点整数向外包络。定义域只需正分母和非负根号。"""
from decimal import Decimal
from fractions import Fraction
from math import isqrt

SCALE = 10**40


def rounded(lo, hi=None):
    if isinstance(lo, Interval):
        return lo
    # 方案中十进常数按精确十进解释，核方差等有限小数也如此
    a = Fraction(str(lo))*SCALE
    b = Fraction(str(lo if hi is None else hi))*SCALE
    return Interval(a.__floor__(), b.__ceil__())


class Interval:
    __slots__ = ("l", "r")

    def __init__(self, l, r):
        assert type(l) is int and type(r) is int and l <= r
        self.l, self.r = l, r

    def __neg__(self):
        return Interval(-self.r, -self.l)

    def __add__(self, value):
        other = rounded(value)
        return Interval(self.l+other.l, self.r+other.r)

    __radd__ = __add__

    def __sub__(self, value):
        return self + (-rounded(value))

    def __rsub__(self, value):
        return -self + value

    def __mul__(self, value):
        a = rounded(value)
        products = self.l*a.l, self.l*a.r, self.r*a.l, self.r*a.r
        return Interval(min(products)//SCALE, -((-max(products))//SCALE))

    __rmul__ = __mul__

    def reciprocal(self):
        assert self.l > 0
        return Interval(SCALE*SCALE//self.r, -((-SCALE*SCALE)//self.l))

    def __truediv__(self, value):
        return self*rounded(value).reciprocal()

    def __rtruediv__(self, value):
        return self.reciprocal()*value

    def sqrt(self):
        return Interval(isqrt(self.l*SCALE), isqrt(self.r*SCALE)+1)

    def exp(self):
        # 1+t <= exp(t) <= 1/(1-t)，随后反复平方
        t = self/(2**50)
        assert -SCALE < t.l <= t.r < SCALE
        box = Interval((1+t).l, (1/(1-t)).r)
        for _ in range(50):
            box = box*box
        return box

    def hull(self, x):
        return Interval(min(self.l, x.l), max(self.r, x.r))

    def width(self):
        return Interval(self.r-self.l, self.r-self.l)

    def lower(self):
        return Interval(self.l, self.l)

    def upper(self):
        return Interval(self.r, self.r)

    def __repr__(self):
        # 展示时仍向外取整到小数点后 12 位
        return f"[{Decimal(self.l//(SCALE//10**12)).scaleb(-12)}, {Decimal(-((-self.r)//(SCALE//10**12))).scaleb(-12)}]"


ZERO = rounded(0)


class Jet:
    __slots__ = ("v", "d")

    def __init__(self, v, d=ZERO):
        self.v, self.d = rounded(v), rounded(d)

    @staticmethod
    def promote(x):
        return x if isinstance(x, Jet) else Jet(x)

    def __add__(self, value):
        a = Jet.promote(value)
        return Jet(self.v+a.v, self.d+a.d)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.v, -self.d)

    def __sub__(self, value):
        return self + (-Jet.promote(value))

    def __rsub__(self, value):
        return -self + value

    def __mul__(self, value):
        a = Jet.promote(value)
        return Jet(self.v*a.v, self.v*a.d + self.d*a.v)

    __rmul__ = __mul__

    def __truediv__(self, value):
        a = Jet.promote(value)
        q = self.v/a.v
        return Jet(q, (self.d-q*a.d)/a.v)

    def __rtruediv__(self, value):
        return Jet.promote(value)/self

    def sqrt(self):
        r = self.v.sqrt()
        return Jet(r, self.d/(2*r))

    def exp(self):
        e = self.v.exp()
        return Jet(e, self.d*e)

    @staticmethod
    def max(x, y):
        # 只用于取整半径的离散分支，无需传播其导数
        return Jet(Interval(max(x.v.l, rounded(y).l), max(x.v.r, rounded(y).r)))

    @staticmethod
    def radius(x):
        lo, hi = -((-x.v.l)//SCALE), -((-x.v.r)//SCALE)
        assert lo == hi, ("radius", x.v)
        return lo

    @staticmethod
    def inside(u, radius):
        a, b = (1-radius)*SCALE, (16+radius)*SCALE
        if a < u.v.l and u.v.r < b:
            return True
        assert u.v.r < a or u.v.l > b, ("tile", u.v)
        return False

    @staticmethod
    def emits(alpha):
        lo = alpha.v.l * 255
        hi = alpha.v.r * 255
        assert hi < SCALE or lo > SCALE, ("threshold", alpha.v)
        return lo > SCALE

    @staticmethod
    def check(x, y, d, f, alpha):
        assert d.v.l > SCALE//5 and max(-x.v.l, x.v.r, SCALE//2)*f.v.r*4 < 169*SCALE*d.v.l
        assert 0 <= alpha.v.l and alpha.v.r < 99*SCALE//100
