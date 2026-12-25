"""Rational one-dimensional optical PSF and finite pixel response functions."""
from bisect import bisect_right
from fractions import Fraction as Q



def num(x):
    """Never let fixed-width payloads in Fraction enter the proof arithmetic."""
    if type(x) is Q:
        a, b = x.numerator, x.denominator
        if type(a) is not int or type(b) is not int or b <= 0:
            raise ValueError("expected Fraction with builtin int numerator and denominator")
        return Q(a, b)
    if type(x) not in (int, str):
        raise ValueError("use integer or rational string")
    return Q(x)


class PSF:
    """Symmetric triangular PSF. n>0 replaces each density cell by its exact average."""
    def __init__(self, radius, n=0):
        self.r = num(radius)
        if self.r <= 0 or type(n) is not int or n < 0 or n % 2:
            raise ValueError("positive radius and nonnegative even count required")
        self.n = n
        self.knots = tuple(-self.r+2*self.r*i/(n or 2) for i in range((n or 2)+1))
        self.cdf_values = tuple(self.original(t) for t in self.knots)
        self.w1 = 2*self.r/(3*n*n) if n else Q(0)
        self.tv = Q(1, 2*n) if n else Q(0)

    def original(self, x):
        if x <= -self.r:
            return Q(0)
        if x >= self.r:
            return Q(1)
        z = (1-abs(x)/self.r)**2/2
        return z if x < 0 else 1-z

    def cdf(self, x):
        if not self.n:
            return self.original(x)
        if x <= -self.r:
            return Q(0)
        if x >= self.r:
            return Q(1)
        i = bisect_right(self.knots, x)-1
        u, v = self.cdf_values[i:i+2]
        return u+(v-u)*(x-self.knots[i])/(self.knots[i+1]-self.knots[i])

    def block(self, a, b):
        return Block(self, num(a), num(b))


class Block:
    """Integrated effective kernel for [a,b]. Width is not divided out."""
    def __init__(self, psf, a, b):
        if a >= b:
            raise ValueError("invalid block")
        self.psf, self.a, self.b = psf, a, b
        self.knots = sorted({t+z for t in psf.knots for z in (a, b)})
        self.values = [psf.cdf(x-a)-psf.cdf(x-b) for x in self.knots]

    def at(self, x):
        if x <= self.knots[0] or x >= self.knots[-1]:
            return Q(0)
        if not self.psf.n:
            return self.psf.cdf(x-self.a)-self.psf.cdf(x-self.b)
        i = bisect_right(self.knots, x)-1
        l, r = self.knots[i:i+2]
        a, b = self.values[i:i+2]
        return a+(b-a)*(x-l)/(r-l)


def projected(parts, s, delta, kernel):
    """Integrate effective kernel times piecewise affine radiance exactly."""
    def interval(l, r, g, f):
        cuts = [l]+[k for k in kernel.knots if l < k < r]+[r]

        def value(u):
            return kernel.at(u)*(g+(f-g)*(u-l)/(r-l))
        return sum((b-a)*(value(a)+4*value((a+b)/2)+value(b))/6
                   for a, b in zip(cuts, cuts[1:]))

    total = Q(0)
    previous = None
    for x, y, h, k, g, f in parts:
        l, r = x-s*h+delta, y-s*k+delta
        if not (l < r and (previous is None or previous == l)):
            raise ValueError("nonmonotone sensor")
        previous = r
        if r > kernel.knots[0] and l < kernel.knots[-1]:
            total += interval(l, r, g, f)
    return total


class Histogram:
    """Arbitrary optical shift histogram, in displacement order. Supports multimodal kernels."""
    def __init__(self, edges, mass):
        self.edges = tuple(map(num, edges))
        self.mass = tuple(map(num, mass))
        self.n = len(self.mass)
        if (not self.n or len(self.edges) != self.n+1 or min(self.mass) < 0
                or sum(self.mass) != 1 or any(x >= y for x, y in zip(self.edges, self.edges[1:]))):
            raise ValueError("invalid PSF histogram")
        # K_[a,b](v) = P([a-v,b-v]) uses the CDF of the reflected displacement.
        self.knots = tuple(-z for z in reversed(self.edges))
        self.cdf_values = [Q(0)]
        for p in reversed(self.mass):
            self.cdf_values.append(self.cdf_values[-1]+p)
        self.r = max(map(abs, self.edges))
        self.tv = self.w1 = Q(0)

    def cdf(self, x):
        if x <= self.knots[0]:
            return Q(0)
        if x >= self.knots[-1]:
            return Q(1)
        i = bisect_right(self.knots, x)-1
        left, right = self.cdf_values[i:i+2]
        return left+(right-left)*(x-self.knots[i])/(self.knots[i+1]-self.knots[i])

    def block(self, a, b):
        return Block(self, num(a), num(b))

    def optical(self, light, a, b):
        """Integrate in the original optical shift direction using projected cumulative light."""
        total = Q(0)

        def response(t):
            return light.primitive(b-t)-light.primitive(a-t)

        for left, right, probability in zip(self.edges, self.edges[1:], self.mass):
            if not probability:
                continue
            cuts = sorted({left, right} | {u-t for t in light.edges for u in (a, b)
                                           if left < u-t < right})
            for l, r in zip(cuts, cuts[1:]):
                total += probability*(r-l)/(right-left)*(
                    response(l)+4*response((l+r)/2)+response(r))/6
        return total
