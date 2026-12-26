"""Synthetic scenes and independent physical reprojection by integrating over optical shifts."""
from bisect import bisect_right
from fractions import Fraction as Q

from optical import Histogram, num
from smooth import Smooth


def nominal(n=8, treatment="w1"):
    return dict(H=2, L="1/8", s=1, delta="1/50", left=-4, bins=64,
                radius=["1/4", "3/8"], psf_w1=["1/250", "1/250"],
                drift=["1/200", "1/200"], q="1/255", n=n, treatment=treatment)


def profile(offset=Q(0)):
    def triangle(x, period):
        t = x % period
        return min(t, period-t)

    def h(x):
        return Q(4, 5)+triangle(x, 2)/12+offset

    def g(x):
        ripple = triangle(x, Q(1, 2))*4
        lo = Q(1, 5)+Q(7, 200)*ripple
        hi = Q(39, 50)+Q(1, 50)*ripple
        if x <= Q(-1, 10):
            return lo
        if x >= Q(1, 10):
            return hi
        a = g(Q(-1, 10))
        return a+5*(x+Q(1, 10))*(g(Q(1, 10))-a)

    xs = sorted({Q(i, 4) for i in range(-32, 33)} | {Q(-1, 10), Q(1, 10)})
    return [(x, y, h(x), h(y), g(x), g(y)) for x, y in zip(xs, xs[1:])]


class Light:
    def __init__(self, parts, s, shift):
        self.edges, self.segments, self.prefix = [], [], [Q(0)]
        for x, y, h, k, g, f in parts:
            l, r = x-s*h+shift, y-s*k+shift
            if l >= r or self.edges and self.edges[-1] != l:
                raise ValueError("invalid projected profile")
            if not self.edges:
                self.edges.append(l)
            self.edges.append(r)
            self.segments.append((g, (f-g)/(r-l)))
            self.prefix.append(self.prefix[-1]+(r-l)*(g+f)/2)

    def primitive(self, t):
        if not self.edges[0] <= t <= self.edges[-1]:
            raise ValueError("incomplete scene support")
        i = min(bisect_right(self.edges, t)-1, len(self.segments)-1)
        g, slope = self.segments[i]
        u = t-self.edges[i]
        return self.prefix[i]+u*(g+slope*u/2)

    def integral(self, a, b, radius):
        """Optical impulse at t translates the unblurred field. Simpson is exact by cell."""
        cuts = {-radius, Q(0), radius}
        cuts.update(u-z for u in (a, b) for z in self.edges if abs(u-z) < radius)
        knots = sorted(cuts)

        def response(t):
            return ((radius-abs(t))/radius**2)*(self.primitive(b-t)-self.primitive(a-t))
        return sum((r-l)*(response(l)+4*response((l+r)/2)+response(r))/6
                   for l, r in zip(knots, knots[1:]))


def witness(offset=Q(0)):
    parts = profile(offset)
    return dict(parts=[[str(z) for z in p] for p in parts], shift=str(offset),
                actual=["32/125", "369/1000"], bias=["-1/400", "1/400"])


def read(proof, spec):
    parts = [tuple(map(num, row)) for row in proof["parts"]]
    delta, s = num(proof["shift"]), num(spec["s"])
    if abs(delta) > num(spec["delta"]):
        raise ValueError("shift")
    h0 = None
    for i, (x, y, h, k, g, f) in enumerate(parts):
        if x >= y or abs(h-k) > num(spec["L"])*(y-x) or not 0 <= min(g, f) <= max(g, f) <= 1:
            raise ValueError("invalid physical segment")
        if i and (x != parts[i-1][1] or h != parts[i-1][3]):
            raise ValueError("disconnected terrain")
        if x <= 0 <= y:
            h0 = h-x*(k-h)/(y-x)
    if h0 is None or abs(h0) > num(spec["H"]):
        raise ValueError("anchor")
    out = []
    for i, (angle, shift) in enumerate(((Q(0), Q(0)), (s, delta))):
        table = None
        if "histograms" in spec:
            if "actual" in proof or "extra" in proof:
                raise ValueError("histogram witness must use the declared table")
            table = Histogram(**spec["histograms"][i])
        actual = num(proof["actual"][i]) if table is None else Q(1)
        bias = num(proof["bias"][i])
        extra = num(proof.get("extra", 0))
        if table is None and (actual <= 0 or extra < 0 or
                (abs(actual-num(spec["radius"][i]))+extra)/3 > num(spec["psf_w1"][i])):
            raise ValueError("optical calibration")
        if abs(bias) > num(spec["drift"][i]):
            raise ValueError("brightness budget")
        light = Light(parts, angle, shift)
        optical = Smooth(actual, extra) if extra else table
        q, start = num(spec["q"]), spec["left"]
        observed = []
        for j in range(start, start+8):
            a, b = Q(j), Q(j+1)
            val = (optical.optical(light, a, b) if optical else light.integral(a, b, actual))+bias
            if not 0 <= val <= 1:
                raise ValueError("would clip")
            code = (val+q/2)//q
            observed.append(str(code*q))
        out.append(observed)
    return out, h0
