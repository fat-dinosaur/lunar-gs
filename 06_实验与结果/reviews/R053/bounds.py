"""Outward integer intervals. No erf, floating-point special functions, pi, or author code."""
from dataclasses import dataclass
from functools import lru_cache

S = 6*10**44   # Exact input units include thirds, halves, and decimal knots.
RHO = S//10**21


def require(ok, what):
    if not ok:
        raise ArithmeticError(what)


def up(n, d):
    return -((-n)//d)


@dataclass(frozen=True, slots=True)
class I:
    lo: int
    hi: int

    def __post_init__(self):
        require(self.lo <= self.hi, "interval order")

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __add__(self, other):
        if type(other) is int:
            other = pt(other*S)
        return I(self.lo+other.lo, self.hi+other.hi)

    __radd__ = __add__

    def __sub__(self, other):
        return self+(-other)

    def __rsub__(self, other):
        return other+(-self)

    def __mul__(self, other):
        if type(other) is int:
            if other < 0:
                return (-self)*(-other)
            return I(self.lo*other, self.hi*other)
        p = (self.lo*other.lo, self.hi*other.hi, self.lo*other.hi, self.hi*other.lo)
        return I(min(p)//S, up(max(p), S))

    __rmul__ = __mul__

    def div(self, k):
        require(type(k) is int and k > 0, "integer divisor")
        return I(self.lo//k, up(self.hi, k))

    def ratio(self, other):
        require(self.lo >= 0 and other.lo > 0, "nonnegative quotient")
        return I((S*self.lo)//other.hi, up(S*self.hi, other.lo))

    def absolute(self):
        return I(0 if self.lo <= 0 <= self.hi else min(abs(self.lo), abs(self.hi)), self.mag())

    def mag(self):
        return max(abs(self.lo), abs(self.hi))

    def mid(self):
        return (self.lo+self.hi)//2

    def overlaps(self, other):
        return self.lo <= other.hi and self.hi >= other.lo


def pt(x):
    return I(x, x)


def rational(p, q):
    return I(p*S//q, up(p*S, q))


ONE, ZERO = pt(S), pt(0)
HALF, QUARTER = pt(S//2), pt(S//4)


def positive_series(x):
    """x>=0 in scaled physical coordinates. Return exp(t²/2), integral_0^t exp(-u²/2)du."""
    require(0 <= x <= 12*S, "series domain")
    a, b = 4*x, 3*S
    num, den = a*a, b*b
    el = eh = pl = ph = S
    elo = ehi = plo = phi = S
    for k in range(1, 421):
        d, v = den*(2*k), den*(2*k+1)
        el, eh = el*num//d, up(eh*num, d)
        pl, ph = pl*num//v, up(ph*num, v)
        elo, ehi = elo+el, ehi+eh
        plo, phi = plo+pl, phi+ph
        if num <= (k+1)*den and (max(eh, ph) <= 4 or k == 420):
            # For both positive series the first omitted ratio and all later ones are <=1/2.
            exp = I(elo, ehi+eh)
            integ = I(plo, phi+ph).ratio(exp)*rational(a, b)
            return exp, integ
    raise ArithmeticError("tail")


EXP16, INT16 = positive_series(12*S)
TAIL = ONE.ratio(EXP16).div(16)
Z = 2*(INT16+I(0, TAIL.hi))  # Full standard-normal Gaussian integral, not assumed known.


@lru_cache(maxsize=10000)
def at(x):
    """(Phi(x/sigma), phi(x/sigma)), sigma = 3/4. x is an exact scaled integer."""
    if x < 0:
        p, d = at(-x)
        return ONE-p, d
    if x >= 12*S:
        return I(S-TAIL.ratio(Z).hi, S), I(0, ONE.ratio(EXP16*Z).hi)
    e, g = positive_series(x)
    return HALF+g.ratio(Z), ONE.ratio(e*Z)


def normal(x):
    # Independent monotonic range bounds on the interval.
    mag = x.absolute()
    return I(at(x.lo)[0].lo, at(x.hi)[0].hi), I(at(mag.hi)[1].lo, at(mag.lo)[1].hi)


def kernel(x, width):
    """Box-averaged Gaussian (box height one), derivative and integral from -infinity."""
    l, r = x-width.div(2), x+width.div(2)
    a, b = normal(l)
    c, d = normal(r)
    return c-a, (4*(d-b)).div(3), r*c-l*a+(3*(d-b)).div(4)


def digits(raw, places=21, upper=False):
    den = 10**places
    v = up(raw*den, S) if upper else (raw*den)//S
    return f"{'-' if v < 0 else ''}{abs(v)//den}.{abs(v)%den:0{places}d}"


def show(x, places=18):
    return [digits(x.lo, places), digits(x.hi, places, True)]
