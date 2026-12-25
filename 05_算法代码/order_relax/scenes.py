"""Deterministic rational scenes. The LP receives Instance, never the generating path."""
from fractions import Fraction as F
from random import Random

from model import Instance, View, dot, physical_check, require, weights, total

SEED = 27101
L = F(1, 2)
EPS = F(1, 100)
D = F(1, 20)


def render(path, edges, s, shift, noise):
    a = [F() for _ in edges[1:]]
    widths = a.copy()
    for left, right, h, k, light in path:
        u, v = left-s*h+shift, right-s*k+shift
        require(v > u and abs(h-k) <= L*(right-left) and 0 <= light <= 1, "synthetic slope")
        for j, (start, end) in enumerate(zip(edges, edges[1:])):
            if u < end and v > start:
                d = min(end, v)-max(start, u)
                a[j] += light*d
                widths[j] += d
    require(widths == [b-a for a, b in zip(edges, edges[1:])], "incomplete synthetic span")
    return tuple((max(F(), y-noise*w), min(w, y+noise*w)) for y, w in zip(a, widths))


def config(name, n=2, kind="step", noise=EPS, drift=D, third=False, true_shift=F(),
           random_id=0, extra=()):
    require(n % 2 == 0 and abs(true_shift) <= drift, "window")
    rng = Random(SEED+random_id)
    # On i <= x < i+1. All stations include x=0.
    h0 = F(1, 2)
    r = n+10
    heights = {j: h0 for j in range(-r, r+1)}
    if kind == "ridge":
        heights = {i: h0+F(abs((i+2) % 8-4)-2, 5) for i in heights}
    if kind == "random":
        heights = {i: F(rng.randrange(1, 6), 8) for i in heights}
    path = []
    for i in range(-r, r):
        if kind in ("step", "flip"):
            g = F(int(i >= 0))
        elif kind == "flat":
            g = F(1, 2)
        elif kind == "stripes":
            g = F(i//2 % 2)
        elif kind == "gray":
            g = F(3 if i >= 0 else 1, 4)
        elif kind == "mixed":
            g = F((i*i+3*i+1) % 7, 6)
        else:
            g = F(rng.randrange(9), 8)
        path.append((F(i), F(i+1), heights[i], heights[i+1], g))
    views = []
    params = [F(), F(1)]+([F(3, 2)] if third else [])
    shifts = [F()]+[true_shift]*(len(params)-1)
    for k, s in enumerate(params):
        edges = tuple(F(i)-s*h0 for i in range(-n, n+1, 2))
        mass = render(path, edges, s, shifts[k], noise)
        if kind == "flip" and k:
            mass = tuple((2-b, 2-a) for a, b in mass)
        views.append(View(s, (-drift, drift) if k else (F(), F()), edges, mass))
    return Instance(name, tuple(views), other_queries=extra), (None if kind == "flip" else (path, shifts))


def witness(m, source):
    if source is None:
        return None
    path, shifts = source
    # Sweep the independently generated physical segments. Accumulate the two
    # brightness classes times the barycentric decomposition of their slope.
    nodes = []
    z = (F(),)*4
    for left, right, h, k, g in path:
        slope = (k-h)/(right-left)
        f = (1+slope/m.case.L)/2
        rate = (g*f, g*(1-f), (1-g)*f, (1-g)*(1-f))
        nodes.append((left, right, h, k, z, rate))
        z = tuple(a+(right-left)*b for a, b in zip(z, rate))
    _, _, h0, _, center, _ = next(p for p in nodes if p[0] == 0)
    point = [h0, *shifts]
    for idx, (u, s, _) in enumerate(m.events):
        _, col = next(((j, j) for j, route in enumerate(m.routes) if idx in route), (None, None))
        d = shifts[col] if col is not None else F()
        for left, right, h, k, offset, rate in nodes:
            low, high = left-s*h+d, right-s*k+d
            if low <= u <= high:
                ell = (u-low)*(right-left)/(high-low)
                point.extend(a+ell*b-c for a, b, c in zip(offset, rate, center))
                break
        else:
            raise ValueError("missing inverse")
    physical_check(m, point)
    return tuple(point)


def suite():
    return [
        config("AB2"), config("AB3", third=True), config("gray2", kind="gray"),
        config("flat2", kind="flat"), config("flip2", kind="flip"),
        config("ridge4", 4, "ridge", true_shift=D),
        config("mixed4", 4, "mixed", noise=F(), drift=F()),
        config("edge32", 32), config("edge64", 64),
        config("third32", 32, third=True),
        config("wide32", 32, drift=F(3, 5)),
        config("flat32", 32, "flat"), config("flip32", 32, "flip"),
        config("bars32", 32, "stripes", noise=F(), drift=F()),
        config("mix32", 32, "mixed", noise=F(1, 20), drift=F(1, 5), true_shift=F(-1, 8)),
        config("ridge32", 32, "ridge", noise=EPS, drift=D, true_shift=D),
    ]
