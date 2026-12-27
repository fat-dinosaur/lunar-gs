"""Rational cubic and outward fixed-point Gaussian checks. No numerical quadrature library."""
from fractions import Fraction as F
from itertools import product
import json
from math import isqrt, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AXES = ((-64, -44, -20, 0, 20, 44, 64), (-54, -32, -10, 10, 32, 54))
LEVELS = (0, -2, 2, -4, 4)


def parameters():
    path = ROOT/"04_月球数据"/"ratio_geometry"/"vectors.json"
    row, = [r for r in json.loads(path.read_text(encoding="utf-8"), parse_float=F) if r["k"] == 0]
    for data in row["views"]:
        (xx, xy, _), (yx, yy, _) = data["J"]
        det = xx*yy-xy*yx
        B = ((yy/det, -xy/det), (-yx/det, xx/det))
        v, s = data["v"], data["s"]
        a = (v[0]/v[2], v[1]/v[2])
        assert sum(u*u for u in a) < F(41, 100)**2
        assert abs(a[1]) < F(24, 1000)
        assert sum(u*u for r in B for u in r) < 1
        assert all(sum(abs(u) for u in r) < F(7, 10) for r in B)
        yield a, B, s, v


def moments(xs, ys):
    n = len(xs)
    sx, sy = sum(xs), sum(ys)
    return (n*sum(x*x for x in xs)-sx*sx, n*sum(y*y for y in ys)-sy*sy,
            n*sum(x*y for x, y in zip(xs, ys))-sx*sy)


def cubic():
    cams = list(parameters())
    a = [c[0][0] for c in cams]
    var = [sum(x*x for x in B[0])/12 for _, B, _, _ in cams]
    f, g = ((1-u/16)**2 for u in a)
    q = 3*(f*var[1]-g*var[0])/(g-f)
    assert var[0] != var[1] and 0 < f < g
    assert (q+3*var[0])/f == (q+3*var[1])/g
    alpha = F("0.12")/64**3
    assert alpha*(76**3+abs(q)*76) < F("0.45")
    # Per camera store E^3 + (q+3*var) E in common exact integer units.
    polys, rms_factors = [], []
    for (u, _, sun, _), w in zip(cams, var):
        coeff = q+3*w
        unit = 8*u[0].denominator
        b = coeff.numerator*unit**2
        den = coeff.denominator*unit**3
        cal = sun[2]**2/sum(h*h for h in sun)
        rms_factors.append(cal*(alpha/den)**2)
        polys.append({(x, z): coeff.denominator*X**3+b*X
                      for axis in AXES for x in axis for z in range(-128, 129)
                      for X in [unit*x-u[0].numerator*z]})
    records = []
    for axis in AXES:
        points = list(product(axis, repeat=2))
        best_f, perfect = None, []
        for i, j, h in product(LEVELS, LEVELS, range(-16, 17)):
            loc = [(x, 4*h+round(F(i*x+j*y, 8))) for x, y in points]
            if (i, j, h) == (4, 0, 0):
                assert all(2*z == x for x, z in loc)
            xx, yy, xy = moments(*([p[k] for k in loc] for p in polys))
            rms2 = min(r*t for r, t in zip(rms_factors, (xx, yy)))/len(points)**2
            assert rms2 >= F(".003")**2 and xy > 0
            r2 = F(xy*xy, xx*yy)
            assert r2 <= 1
            if i == j == 0:
                if h == 0:
                    gap = float(1-r2)/(1+sqrt(r2))
                    assert gap > 0
                if best_f is None or r2 > best_f[0]:
                    best_f = r2, h
            if r2 == 1:
                perfect.append((i, j, h))
                rms = sqrt(rms2)
        assert perfect == [(4, 0, 0)] and best_f[0] < 1
        records.append(dict(axis=len(axis), v1=float(var[0]), v2=float(var[1]), q=float(q),
                            best_F_h=best_f[1]/2, truth_gap=gap, false_T_min_rms=rms,
                            perfect_T_count=len(perfect)))
    return records


# Integer endpoints in multiples of 1/D. Each primitive rounds outward.
D = 10**15


def exp_bound(x, upper):
    # exp(x/D) = exp(x/(16D))^16. Taylor degree 16, |remainder|<1/D.
    assert abs(x) <= 8*D
    s = -1 if upper else 1
    lo, hi = D, D
    for j in range(16, 0, -1):
        u, v = sorted((lo*x, hi*x))
        lo, hi = D+u//(16*j*D), D-((-v)//(16*j*D))
    y = hi+1 if upper else lo-1
    assert y > 0
    for _ in range(4):
        y = s*((s*y*y)//D)
    return y


class I:
    __slots__ = ("l", "h")

    def __init__(self, l, h):
        assert l <= h
        self.l, self.h = l, h

    def __add__(self, o):
        return I(self.l+o.l, self.h+o.h)

    def __sub__(self, o):
        return I(self.l-o.h, self.h-o.l)

    def __mul__(self, o):
        p = (self.l*o.l, self.h*o.l, self.l*o.h, self.h*o.h)
        return I(min(p)//D, -((-max(p))//D))

    def __truediv__(self, o):
        assert o.l > 0
        return self*I(D*D//o.h, -((-D*D)//o.l))

    def sqrt(self):
        assert self.l >= 0
        return I(isqrt(self.l*D), isqrt(self.h*D)+1)

    def exp(self):
        return I(exp_bound(self.l, False), exp_bound(self.h, True))

    def scale(self, k):
        return I(min(k*self.l, k*self.h), max(k*self.l, k*self.h))


def lit(q):
    q = F(q)*D
    return I(q.numerator//q.denominator, -((-q.numerator)//q.denominator))


def normalize(v):
    n = lit(sum(x*x for x in v)).sqrt()
    return tuple(lit(x)/n for x in v)


def box(a, B, s, v, n):
    sun, view = normalize(s), normalize(v)
    assert sun[2].l > 55*D//100 and view[2].l > 92*D//100
    grid = [F(2*i+1-n, 2*n) for i in range(n)]
    offsets = [tuple(lit(x*u+y*w) for x, y in B) for u, w in product(grid, repeat=2)]
    return tuple(map(lit, a)), offsets, sun, view


def gaussian(x, y):
    return ((x*x+y*y)*lit(F(-1, 2048))).exp().scale(2)


def sample(cam, E, N, proposal):
    (ax, ay), offsets, s, v = cam
    u, w = lit(E)-ax*proposal, lit(N)-ay*proposal
    result = lit(0)
    for du, dw in offsets:
        q, r = u+du, w+dw
        z = I(0, 2*D)
        for _ in range(9):
            x, y = q+ax*z, r+ay*z
            z = gaussian(x, y)
        x, y = q+ax*z, r+ay*z
        assert max(-x.l, x.h, -y.l, y.h) < 76*D
        p1, p2 = (z*k*lit(F(-1, 1024)) for k in (x, y))
        i, e = (h-c*p1-d*p2 for c, d, h in (s, v))
        U, V = x*lit(F(1, 32)), y*lit(F(1, 32))
        rho = lit(".30")*(lit(".14")*U*U+lit(".04")*V+lit(".025")*V*V).exp()
        result = result+rho*i/(i+e)
    mean = result/lit(len(offsets))
    assert mean.h-mean.l <= 10**5  # 1e-10
    return mean.l


def bounds(img, n):
    xx, yy, xy = moments(*img)
    size = len(img[0])
    assert 0 < xy and xy*xy <= xx*yy
    sd = [lit(F(x, (D*size)**2)).sqrt() for x in (xx, yy)]
    chord = (lit(2)-lit(F(xy*xy, xx*yy)).sqrt().scale(2)).sqrt()
    err = lit(F(2, 1000*24*n*n)+F(1, 10**10))
    radius = (err/sd[0]+err/sd[1]).scale(2)
    rms = min(t.l for t in sd)-err.h
    assert rms > 3*D//1000
    return max(chord.l-radius.h, 0), chord.h+radius.h, rms


def certify(n=2):
    cams = [box(*c, n) for c in parameters()]
    records = []
    for quantize, axis in product((False, True), AXES):
        points = list(product(axis, repeat=2))
        depths = [gaussian(lit(e), lit(k)) for e, k in points]
        if quantize:
            for i, t in enumerate(depths):
                a = (8*t.l+D//2)//D
                assert 2*max(abs(8*t.l-a*D), abs(8*t.h-a*D)) < D
                depths[i] = lit(F(a, 8))
        intervals = []
        for sign in (1, -1):
            img = [[sample(c, e, k, t.scale(sign)) for (e, k), t in zip(points, depths)]
                   for c in cams]
            intervals.append(bounds(img, n))
        (l1, h1, t1), (l2, h2, t2) = intervals
        assert l1 > h2
        records.append(dict(axis=len(axis), quantized=int(quantize), subdivisions=n,
                            true_lo=l1/D, true_hi=h1/D, false_lo=l2/D, false_hi=h2/D,
                            rms_floor=min(t1, t2)/D, gap_floor=(l1*l1-h2*h2)/(2*D*D)))
    return records


if __name__ == "__main__":
    for line in cubic()+certify():
        print(line)
