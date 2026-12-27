"""Outward binary64 intervals. Constants from the tables are exact real inputs."""
from math import factorial
import numpy as np


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


class I:
    __array_priority__ = 1000

    def __init__(self, lo, hi=None):
        self.l = np.asarray(lo, dtype=float)
        self.u = self.l if hi is None else np.asarray(hi, dtype=float)
        if hi is not None and not np.all(self.l <= self.u):
            raise ValueError("unordered enclosure")

    def __neg__(self):
        return I(-self.u, -self.l)

    def __add__(self, other):
        b = iv(other)
        return I(down(self.l+b.l), up(self.u+b.u))

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-iv(other))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        b = iv(other)
        a, c, d, e = self.l*b.l, self.l*b.u, self.u*b.l, self.u*b.u
        return I(down(np.minimum(np.minimum(a, c), np.minimum(d, e))),
                 up(np.maximum(np.maximum(a, c), np.maximum(d, e))))

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = iv(other)
        if np.any((b.l <= 0) & (0 <= b.u)):
            raise ValueError("possible division by zero")
        return self * I(down(1./b.u), up(1./b.l))

    def __rtruediv__(self, other):
        return iv(other)/self

    def sqrt(self):
        if np.any(self.l <= 0):
            raise ValueError("no positive discriminant proof")
        return I(down(np.sqrt(self.l)), up(np.sqrt(self.u)))

    def __getitem__(self, idx):
        return I(self.l[idx], self.u[idx])

    def sign(self):
        if self.l.min() > 0:
            return 1
        if self.u.max() < 0:
            return -1
        raise ValueError(f"sign not proven {self.extent()}")

    def extent(self):
        return [float(self.l.min()), float(self.u.max())]

    def hull(self, axis=None):
        return I(self.l.min(axis=axis), self.u.max(axis=axis))


def iv(x):
    return x if isinstance(x, I) else I(x)


def around(a):
    return I(down(float(a)), up(float(a)))


def dot(a, b):
    return sum(iv(a[i])*b[i] for i in range(3))


def plus(a, b):
    return tuple(a[i]+b[i] for i in range(3))


def times(a, k):
    return tuple(v*k for v in a)


def _poly(x, sine):
    # Taylor through degree 24 or 25. At |x| <= 1.25 the remainders are < 1e-20.
    x = iv(x)
    t = -(x*x)
    odd = int(sine)
    s = I(1.)/around(factorial(24+odd))
    for i in range(11, -1, -1):
        s = s*t + I(1.)/around(factorial(2*i+odd))
    return (s*x if sine else s) + I(-1.e-20, 1.e-20)


def sc(x):
    # On this quadrant both functions increase.
    if x.l.min() < -1.25 or x.u.max() > 0.:
        raise ValueError("not the primary-site quadrant")
    return tuple(I(_poly(x.l, k).l, _poly(x.u, k).u) for k in (True, False))


R = 1737400
RAD = around(np.pi)/180
LON = (around(291.2747045)-360)*RAD
LAT = around(-50.8045453)*RAD
C0 = sc(around(-50.94)*RAD)[1]


def basis(east, north):
    """Unit radial vector and derivatives of R*n with respect to E, N."""
    a, b = sc(LON + iv(east)/(R*C0))
    s, c = sc(LAT + iv(north)/R)
    return (c*b, c*a, s), (-c*a/C0, c*b/C0, I(0.)), (-s*b, -s*a, c)


E, N, H = I(-164., 164.), I(-1956., 1956.), I(-11000., 11000.)
D, DE, DN = basis(E, N)
D0 = basis(0., 0.)[0]
