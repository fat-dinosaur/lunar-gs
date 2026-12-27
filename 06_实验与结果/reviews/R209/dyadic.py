"""Small closed intervals in units of 2^-120. No external numeric library."""
from fractions import Fraction
from math import isqrt

S = 1 << 120


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def ceildiv(n, d):
    return -((-n)//d)


def floor_pow(x):
    # Lower endpoint of (1 + (x/S)/2^58)^(2^58) in fixed point.
    p = S + (x >> 58)
    require(p > 0, "negative binomial base")
    for _ in range(58):
        p = p*p // S
    require(p > 0, "exponential underflow")
    return p


class D:
    __slots__ = "lo", "hi"

    def __init__(self, lo, hi):
        if not (type(lo) is type(hi) is int and lo <= hi):
            raise ArithmeticError((lo, hi))
        self.lo, self.hi = lo, hi

    def __add__(self, x):
        x = box(x)
        return D(self.lo+x.lo, self.hi+x.hi)

    __radd__ = __add__

    def __neg__(self):
        return D(-self.hi, -self.lo)

    def __sub__(self, x):
        x = box(x)
        return D(self.lo-x.hi, self.hi-x.lo)

    def __rsub__(self, x):
        return box(x)-self

    def __mul__(self, x):
        if type(x) is int:
            return (D(x*self.lo, x*self.hi) if x >= 0
                    else D(x*self.hi, x*self.lo))
        x = box(x)
        v = self.lo*x.lo, self.lo*x.hi, self.hi*x.lo, self.hi*x.hi
        return D(min(v)//S, ceildiv(max(v), S))

    __rmul__ = __mul__

    def __truediv__(self, x):
        x = box(x)
        require(x.lo > 0, "division by nonpositive interval")
        low = self.lo*S // (x.hi if self.lo >= 0 else x.lo)
        high = ceildiv(self.hi*S, x.lo if self.hi >= 0 else x.hi)
        return D(low, high)

    def __rtruediv__(self, x):
        return box(x)/self

    def sq(self):
        a, b = self.lo*self.lo, self.hi*self.hi
        low = 0 if self.lo <= 0 <= self.hi else min(a, b)
        return D(low//S, ceildiv(max(a, b), S))

    def root(self):
        require(self.lo >= 0, "negative radicand")
        return D(isqrt(self.lo*S), isqrt(self.hi*S)+1)

    def exp(self):
        # (1+x/n)^n <= exp(x) <= 1/(1-x/n)^n.
        return D(floor_pow(self.lo), ceildiv(S*S, floor_pow(-self.hi)))

    def centre(self):
        m = (self.lo + self.hi)//2
        return D(m, m)

    def magnitude(self):
        return max(-self.lo, self.hi)

    def bounds(self, places=14):
        def decimal(i):
            a, b = divmod(abs(i), 10**places)
            return ("-" if i < 0 else "") + f"{a}.{b:0{places}d}"
        return [decimal(self.lo*10**places//S), decimal(ceildiv(self.hi*10**places, S))]

    def __repr__(self):
        return str(self.bounds())


def box(x):
    if isinstance(x, D):
        return x
    if type(x) is int:
        return D(x*S, x*S)
    if type(x) not in (str, Fraction):
        raise TypeError("exact input required")
    r = Fraction(x)
    return D(r.numerator*S//r.denominator, ceildiv(r.numerator*S, r.denominator))


def hull(values):
    values = list(values)
    return D(min(t.lo for t in values), max(t.hi for t in values))


def pieces(z, n):
    require(isinstance(n, int) and n > 0, "positive number of pieces")
    for i in range(n):
        yield D(z.lo+i*(z.hi-z.lo)//n, z.lo+(i+1)*(z.hi-z.lo)//n)


def log_box(t, places=13):
    """For small seed tables only. Monotone comparisons, no floating logarithms."""
    def bracket(value):
        left, right = -S, S
        require(D(left, left).exp().hi < value < D(right, right).exp().lo, "log range")
        while right-left > 1:
            mid = (left+right)//2
            u = D(mid, mid).exp()
            if u.hi < value:
                left = mid
            elif u.lo > value:
                right = mid
            else:
                # Resolve an overlap via a wider pair, or fail closed.
                a, b = mid-(1 << 74), mid+(1 << 74)
                require(D(a, a).exp().hi < value < D(b, b).exp().lo, "log ambiguity")
                return a, b
        return left, right
    return D(bracket(t.lo)[0], bracket(t.hi)[1]).bounds(places)
