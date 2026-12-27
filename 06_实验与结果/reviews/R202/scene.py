"""Independent scene definitions. R194 supplies the fixed-point interval primitives."""
from fractions import Fraction as F
from math import acos
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"R194"))
from scalar import I, D, unit, dot, number as n


def endpoints(x):
    return I(x.lo, x.lo), I(x.hi, x.hi)


def norm(x):
    return dot(x, x).sqrt()


def minus(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def directions():
    file = HERE.parents[2]/"04_月球数据"/"ratio_geometry"/"vectors.json"
    row, = [r for r in json.loads(file.read_text(encoding="utf-8"), parse_float=F) if r["k"] == 0]
    views = row["views"]
    assert len(views) == 2
    s = unit(tuple(map(n, views[0]["s"])))
    v, w = [unit(tuple(map(n, cam["v"]))) for cam in views]
    inv = []
    for cam in views:
        (a, b, _), (c, d, _) = cam["J"]
        inv.append(tuple(n(x/(a*d-b*c)) for x in (d, -b, -c, a)))
    return s, v, w, inv


S, V, W, BOX = directions()


def suns():
    # Basis of the plane defined by the prescribed axial projection.
    r = n(63*63+77*77).sqrt()
    c = (63*S[1]-77*S[2])/r
    R2 = 1-c*c

    def sky(x, y):
        return x, (63*c+77*y)/r, (-77*c+63*y)/r
    original = sky(n("-.75"), (R2-n(".75")**2).sqrt())
    h, k = W[0], (77*W[1]+63*W[2])/r
    target = dot(S, V)-c*(63*W[1]-77*W[2])/r
    length2 = h*h+k*k
    z = (length2*R2-target*target).sqrt()
    branches = [sky((h*target-e*k*z)/length2, (k*target+e*h*z)/length2) for e in (1, -1)]
    for sun in [original]+branches:
        dot(sun, sun).bound(".9999999999", "1.0000000001")
        ((63*sun[1]-77*sun[2])/r-c).bound("-.000000001", ".000000001")
        sun[2].bound(".39", 1)
    for sun in branches:
        (dot(sun, W)-dot(S, V)).bound("-.000000001", ".000000001")
    return original, *branches


WEST, STRONG, WEAK = suns()


def cosine(x):
    # Through degree 50. 4^51/51! < 1e-30.
    x.bound(-4, 4)
    z = x*x
    p = n(1)
    for j in range(50, 1, -2):
        p = 1-p*z/(j*(j-1))
    return p+I(-1, 1)


def angle(s, v):
    t = dot(s, v)
    mid = n(str(acos(t.lo/D)))
    left, right = mid-n("1e-11"), mid+n("1e-11")
    assert 0 < left.lo < right.hi < 2*D
    assert cosine(left).lo > t.hi and cosine(right).hi < t.lo
    return I(left.lo, right.hi)


class Camera:
    def __init__(self, s, v):
        self.s, self.v = s, v
        self.a = tuple(x/v[2] for x in v[:2])
        self.u = tuple(x/s[2] for x in s[:2])
        self.b = tuple((x+y)/(s[2]+v[2]) for x, y in zip(s[:2], v[:2]))
        self.c = minus(self.u, self.b)
        self.phase = angle(s, v)
        norm(self.a).bound(0, ".406")
        norm(self.u).bound(0, "2.4")

    def ell(self, m):
        return ((1+dot(m, self.u))/(1+dot(m, self.b))).log()

    def ray(self, x, sign):
        z = I(min(0, 2*sign*D), max(0, 2*sign*D))
        for _ in range(12):
            pos = tuple(p+a*z for p, a in zip(x, self.a))
            z = sign*2*(-dot(pos, pos)/2048).exp()
        pos = tuple(p+a*z for p, a in zip(x, self.a))
        return pos, tuple(p*z/1024 for p in pos)


A1 = Camera(S, V)
A2 = Camera(WEST, W)
FIXED = Camera(WEST, V)
SOLUTIONS = dict(near=A2, fixed=FIXED, strong=Camera(STRONG, W), weak=Camera(WEAK, W))
