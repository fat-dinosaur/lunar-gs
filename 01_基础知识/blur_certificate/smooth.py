"""Compact C² PSF formed by two triangles. Exact rational polynomial quadrature."""
from fractions import Fraction as Q


class Smooth:
    def __init__(self, radius, extra):
        if min(radius, extra) <= 0:
            raise ValueError("two positive radii required")
        self.r = radius+extra
        self.scale = radius**2*extra**2
        self.coefficients = {}
        for i, a in enumerate((1, -2, 1)):
            for j, b in enumerate((1, -2, 1)):
                k = -self.r+i*radius+j*extra
                self.coefficients[k] = self.coefficients.get(k, 0)+a*b
        self.knots = sorted(self.coefficients)

    def density(self, x):
        if abs(x) >= self.r:
            return Q(0)
        return sum(v*(x-k)**3 for k, v in self.coefficients.items() if k < x)/(6*self.scale)

    def cdf(self, t):
        if abs(t) >= self.r:
            return Q(int(t > 0))
        return sum(v*(t-k)**4 for k, v in self.coefficients.items() if k < t)/(24*self.scale)

    def optical(self, light, a, b):
        cuts = set(self.knots)
        cuts.update(u-z for u in (a, b) for z in light.edges if abs(u-z) < self.r)
        knots = sorted(cuts)

        def response(t):
            return self.density(t)*(light.primitive(b-t)-light.primitive(a-t))
        # Boole's rule is exact up to order five.
        result = Q(0)
        for l, r in zip(knots, knots[1:]):
            result += (r-l)/90*sum(k*response(l+(r-l)*j/4)
                                    for j, k in enumerate((7, 32, 12, 32, 7)))
        return result

    def effective(self, parts, angle, shift, a, b):
        """Second evaluation by segment clipping, quartic effective kernel and open quadrature."""
        knots = {u-t for u in (a, b) for t in self.knots}
        total = Q(0)
        # Open five-point Newton-Cotes also integrates degree five.
        weights = (11, -14, 26, -14, 11)
        for x, y, h, k, g, f in parts:
            start, end = x-angle*h+shift, y-angle*k+shift
            if end <= a-self.r or start >= b+self.r:
                continue
            cuts = sorted({start, end} | {t for t in knots if start < t < end})
            for l, r in zip(cuts, cuts[1:]):
                for j, weight in enumerate(weights, 1):
                    u = l+(r-l)*j/6
                    radiance = g+(f-g)*(u-start)/(end-start)
                    total += (r-l)*weight/20*radiance*(self.cdf(b-u)-self.cdf(a-u))
        return total
