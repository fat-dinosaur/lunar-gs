"""R184. Fixed-point centres for five-node detector integration, standard library."""
import json
from fractions import Fraction as F
from math import isqrt, prod
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEOM = HERE.parents[2] / "04_月球数据" / "ratio_geometry" / "vectors.json"
S = 10**40
PIXEL = S // 10**20


def need(condition, context):
    if not condition:
        raise ArithmeticError(context)


def down(v):
    return v.numerator*S // v.denominator


def unit(v):
    norm2 = sum(x*x for x in v)
    def entry(x):
        r = x*x / norm2
        y = isqrt(S*S*r.numerator//r.denominator)
        return y if x > 0 else -y
    return tuple(entry(x) for x in v)


def gauss():
    """Roots of 8P5, and bounds for each weight on [-1/2,1/2]."""
    def f(x):
        return x * (63*x**4 - 70*x*x*S*S + 15*S**4)
    def positive(lo, hi):
        lo, hi = lo*S//10, hi*S//10
        need(f(lo)*f(hi) < 0, "P5 bracket")
        while hi-lo > 1:
            mid = (lo+hi)//2
            if f(mid)*f(lo) > 0:
                lo = mid
            else:
                hi = mid
        need(f(lo)*f(hi) < 0, "P5 root")
        l, r = F(lo, S), F(hi, S)
        d1 = 315*l**4-210*r**2+15
        d2 = 315*r**4-210*l**2+15
        need(d1*d2 > 0, "P5 derivative")
        low = 64/((1-l*l)*max(d1*d1, d2*d2))
        high = 64/((1-r*r)*min(d1*d1, d2*d2))
        w = down(low)
        need(w > 0 and 0 <= high-F(w, S) < F(1, 10**34), "weight")
        return F(lo, 2*S), w
    roots = [positive(5, 6), positive(9, 10)]
    return [(F(), down(F(64, 225)))] + [(k*x, w) for x, w in roots for k in (-1, 1)]


class Camera:
    def __init__(self, data):
        self.sun = unit(data["s"])
        self.view = unit(data["v"])
        self.a = tuple(x/data["v"][2] for x in data["v"][:2])
        self.ax, self.ay = map(down, self.a)
        (x, y, _), (z, w, _) = data["J"]
        det = x*w-y*z
        self.B = ((w/det, -y/det), (-z/det, x/det))
        need(sum(v*v for v in self.a) < F(41, 100)**2, "camera slope")
        need(abs(self.a[1]) < F(24, 1000), "north slope")
        for col in zip(*self.B):
            need(sum(v*v for v in col) < F(67, 100)**2, "box column")
        for row in self.B:
            need(sum(map(abs, row)) < F(7, 10), "box row")
        need(554*S < 1000*self.sun[2] < 565*S-1000 and 1000*self.view[2] > 926*S,
             "vertical directions")
        self.nodes = []
        for u, wu in RULE:
            for v, wv in RULE:
                bx, by = (down(u*b+v*c) for b, c in self.B)
                self.nodes.append((bx, by, wu*wv))


RULE = gauss()
source = json.loads(GEOM.read_bytes(), parse_float=F, parse_int=F)
central, = (obj["views"] for obj in source if obj["k"] == 0)
CAM = tuple(map(Camera, central))
need(len(CAM) == 2, "two views required")


def ex(x):
    """Approximate exp(x/S)*S at integer x with absolute integer error < 1e8."""
    need(-6*S <= x <= S, "exp domain")
    z = x//128
    v = S
    for k in range(18, 0, -1):
        v = S + z*v//(k*S)
    for _ in range(7):
        v = v*v//S
    return v


def point(e, n, a, b, sign):
    # Scalar Newton is a proposal only. Test the fixed-point residual explicitly.
    h = 0
    for _ in range(8):
        x, y = e+a*h//S, n+b*h//S
        phi = 2*sign*ex(-(x*x+y*y)//(2048*S))
        if abs(h-phi) <= 10**12:
            need(abs(h) <= 3*S and max(abs(x), abs(y)) < 74*S, "ray domain")
            return x, y, h
        derivative = S + phi*(x*a+y*b)//(1024*S*S)
        h += (phi-h)*S//derivative
    raise ArithmeticError("unverified intersection")


def pixel(cam, e, n, g, sign=1, flip=False, lambert=False):
    """e,n integer metres. g is the query height in units 1/S m."""
    need(max(abs(e), abs(n)) <= 64 and abs(g) <= 20*S, "query domain")
    a, b = cam.ax, cam.ay
    qe, qn = e*S-a*g//S, n*S-b*g//S
    se, sn, su = cam.sun
    if flip:
        se = -se
    ve, vn, vu = cam.view
    tot = 0
    for dx, dy, wt in cam.nodes:
        x, y, h = point(qe+dx, qn+dy, a, b, sign)
        rho = 3*ex((140*x*x+1280*y*S+25*y*y)//(1024000*S))//10
        inc = su+(se*x+sn*y)*h//(1024*S*S)
        em = vu+(ve*x+vn*y)*h//(1024*S*S)
        need(S//2 < inc < 61*S//100 and 9*S//10 < em < 101*S//100, "angles")
        den = (isqrt(S*S+(x*x+y*y)*h*h//(1024*S)**2)
               if lambert else inc+em)
        tot += wt * (rho*inc//den)
    return tot//(S*S)


def light():
    """C by log ratio via the atanh series, including enclosure of all four pixels."""
    def log_ratio(top, bot):
        t = F(top-bot, top+bot)
        need(abs(t) <= F(1, 10), "log series")
        r = 2*sum(t**k/k for k in range(1, 26, 2))
        tail = 2*abs(t)**27/(27*(1-t*t))
        return down(r-tail), down(r+tail)+1
    result = {}
    for name, lam in (("LS", False), ("Lambert", True)):
        for sign in (1, -1):
            plus, minus = [], []
            for flag in (True, False):
                vals = [pixel(CAM[0], e, 0, 0, sign, (e > 0) == flag, lam)
                        for e in (20, -20)]
                need(min(vals) > PIXEL, "log argument")
                (plus if flag else minus).extend(vals)
            lo, hi = [log_ratio(prod(x+d for x in plus), prod(x-d for x in minus))[j]
                      for j, d in enumerate((-PIXEL, PIXEL))]
            need(lo <= hi and (hi < -45*S//1000 if sign == 1 else lo > 45*S//1000),
                 "lighting sign")
            result[name+str(sign)] = [lo, hi]
    return result
