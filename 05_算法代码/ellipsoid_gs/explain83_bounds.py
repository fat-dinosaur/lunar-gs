"""Integer enclosures for full, untruncated, point-sampled stereo alpha blending.

All parsed binary64 numbers denote exact dyadics. No inference from a solver status.
"""
from copy import deepcopy
from fractions import Fraction as Q
from math import isfinite
from functools import lru_cache

import numpy as np

S = 1 << 96
ZERO, ONE = (0, 0), (S, S)


def check(test, name):
    if not test:
        raise ValueError(name)


def number(x):
    check(isinstance(x, (int, float, np.integer, np.floating)) and isfinite(x), "finite scalar")
    return Q(int(x)) if isinstance(x, (int, np.integer)) else Q(float(x))


def ceil_div(x, n):
    return -((-x)//n)


def grid(x):
    t = number(x)*S
    return t.numerator//t.denominator, ceil_div(t.numerator, t.denominator)


def product(x, y):
    return x[0]*y[0]//S, ceil_div(x[1]*y[1], S)


def complement(x):
    return S-x[1], S-x[0]


def exp_minus(x):
    """Enclose exp(-x), x an exact nonnegative Fraction."""
    check(x >= 0, "invalid squared distance")
    if x == 0:
        return ONE
    if x >= 96:
        return (0, 1)  # e > 2
    # Alternating Taylor series through 24 (upper) and 25 (lower), x/128 < 1.
    t = x*S/128
    l, h = t.numerator//t.denominator, ceil_div(t.numerator, t.denominator)
    lo = hi = tl = th = S
    for k in range(1, 26):
        tl, th = tl*l//(S*k), ceil_div(th*h, S*k)
        if k % 2:
            lo -= th
            if k != 25:
                hi -= tl
        else:
            lo += tl
            hi += th
    out = max(0, lo), min(hi, S)
    for _ in range(7):
        out = product(out, out)
    return out


def footprint(cam, row, pixels):
    """Project an SPD ellipsoid. Quaternion wxyz is normalized algebraically."""
    f, base, blur = map(number, cam)
    check(f > 0 and base > 0 and blur >= 0, "rig")
    X, Y, Z = map(number, row["xyz"])
    w, x, y, z = map(number, row["quat"])
    scales = tuple(map(number, row["scale"]))
    d = w*w+x*x+y*y+z*z
    check(Z > 0 and d > 0 and len(scales) == 3 and min(scales) > 0, "geometry")
    r = [[1-2*(y*y+z*z)/d, 2*(x*y-w*z)/d, 2*(x*z+w*y)/d],
         [2*(x*y+w*z)/d, 1-2*(x*x+z*z)/d, 2*(y*z-w*x)/d],
         [2*(x*z-w*y)/d, 2*(y*z+w*x)/d, 1-2*(x*x+y*y)/d]]
    eyes = []
    for eye in (0, 1):
        u, v = f*(X-eye*base)/Z, f*Y/Z
        k = [[scales[j]*(f*r[i][j]-uv*r[2][j])/Z for j in range(3)]
             for i, uv in enumerate((u, v))]
        a = blur+sum(t*t for t in k[0])
        b = sum(t*h for t, h in zip(*k))
        c = blur+sum(t*t for t in k[1])
        det = a*c-b*b
        check(det > 0, "invalid screen covariance")
        eyes.append((u, v, a, b, c, det))
    g = []
    for eye, xx, yy in pixels:
        check(eye in (0, 1), "camera id")
        u, v, a, b, c, det = eyes[int(eye)]
        du, dv = number(xx)-u, number(yy)-v
        g.append(exp_minus((c*du*du-2*b*du*dv+a*dv*dv)/(2*det)))
    return g


def combine(rows, profiles, bg, alpha):
    """Return all directed coefficient bounds (background last)."""
    order = sorted(range(len(rows)), key=lambda j: rows[j]["xyz"][2])
    peaks = [grid(r["alpha"] if j < len(rows)-1 or alpha is None else alpha)
             for j, r in enumerate(rows)]
    result = []
    for values in zip(*profiles, strict=True):
        out = [ZERO]*len(rows)
        trans = ONE
        for j in order:
            a = product(values[j], peaks[j])
            out[j] = product(trans, a)
            trans = product(trans, complement(a))
        result.append(tuple(out+[product(trans, grid(bg))]))
    return tuple(result)


class Scene:
    def __init__(self, case):
        self._source = case
        self.case = case = deepcopy(case)
        self._saved = deepcopy(case)
        self.eye = [int(p[0]) for p in case["pixels"]]
        check(set(self.eye) == {0, 1} and len(case["image"]) == len(self.eye), "stereo rows")
        self.obs = list(map(grid, case["image"]))
        self.eps = grid(case["eps"])
        check(self.eps[0] >= 0 and 0 <= number(case["bg"]) <= 1, "budget or background")
        check(len(case["old"]) >= 1, "at least one old layer")
        for layer in case["old"]:
            check(0 <= number(layer["alpha"]) <= 1 and 0 <= number(layer["gray"]) <= 1,
                  "old layer")
        self.interval = tuple(map(float, case["interval"]))
        lo, hi = self.interval
        check(0 <= lo <= hi <= 1, "opacity")
        self.old = [footprint(case["cam"], row, case["pixels"]) for row in case["old"]]
        self.cache = {}

    def unchanged(self):
        # The public input contract is plain JSON numbers, lists and dictionaries.
        check(self._saved == self.case and self.case == self._source, "scene mutated")
        return self.case

    def matrices(self, index):
        if index not in self.cache:
            c = self.case
            check(-1 <= index < len(c["options"]), "index")
            if index == -1:
                mat = combine(c["old"], self.old, c["bg"], None)
                self.cache[index] = (mat, mat)
            else:
                opt = c["options"][index]
                g = footprint(c["cam"], opt, c["pixels"])
                self.cache[index] = tuple(combine(c["old"]+[opt], self.old+[g], c["bg"], a)
                                          for a in (0, 1))
        return self.cache[index]


class Problem:
    """An individual menu option and a fixed colour box."""
    def __init__(self, scene, index, bounds, separate=False):
        self.scene, self.index = scene, index
        self.interval = (0., 0.) if index == -1 else scene.interval
        self.separate = separate
        self.base, self.full = scene.matrices(index)
        self.n = len(self.base[0])-1
        check(len(bounds) == self.n*(1+int(separate)), "box dimension")
        self.bounds = tuple((float(l), float(u)) for l, u in bounds)
        check(all(0 <= l <= u <= 1 for l, u in self.bounds), "colour box")
        self.corners = [(grid(l)[0], grid(u)[1]) for l, u in self.bounds]+[(S, S)]
        self.table = lru_cache(maxsize=12)(self._at)

    def _at(self, alpha):
        t, r = float(alpha).as_integer_ratio()
        check(0 <= t <= r, "opacity range")
        out = []
        pad = (ZERO,)*self.n
        for eye, a, b in zip(self.scene.eye, self.base, self.full, strict=True):
            col = tuple((((r-t)*x+t*z)//r, ceil_div((r-t)*y+t*w, r))
                        for (x, y), (z, w) in zip(a, b, strict=True))
            if self.separate:
                col = pad+col if eye else col[:-1]+pad+col[-1:]
            out.append(col)
        return out

    def floats(self, alpha):
        c = np.array([[(x+y)/(2*S) for x, y in row] for row in self.table(alpha)])
        return c[:, :-1], c[:, -1]

    def witness(self, a, colors):
        if not (self.interval[0] <= a <= self.interval[1] and len(colors) == len(self.bounds)
                and all(l <= t <= u for t, (l, u) in zip(colors, self.bounds, strict=True))):
            return False
        x = [grid(t) for t in colors]+[ONE]
        for row, (lo, hi) in zip(self.table(a), self.scene.obs, strict=True):
            low = sum(l*p for (l, _), (p, _) in zip(row, x, strict=True))
            high = sum(h*q for (_, h), (_, q) in zip(row, x, strict=True))
            eps = self.scene.eps[0]
            if low < (hi-eps)*S or high > (lo+eps)*S:
                return False
        return True

    def margin(self, l, u, weights):
        """Return scaled integer lower bound on L-max(U_l,U_u)."""
        check(len(weights) == len(self.scene.obs) and all(type(w) is int for w in weights),
              "integer support vector")
        chosen = [(i, w) for i, w in enumerate(weights) if w]
        obs = self.scene.obs
        low = sum(w*obs[i][w < 0]-abs(w)*self.scene.eps[1] for i, w in chosen)
        def maximum(a):
            table = self.table(a)
            co = [0]*len(self.corners)
            for i, w in chosen:
                for j, pair in enumerate(table[i]):
                    co[j] += w*pair[w >= 0]
            return sum(v*ends[v >= 0] for v, ends in zip(co, self.corners, strict=True))
        return S*low-max(map(maximum, (l, u)))

    def verify(self, result):
        """No solver call. Reject uncovered gaps, incorrect boxes or failed inequalities."""
        if result["status"] == "feasible":
            check(self.witness(result["a"], result["x"]), "bad primal")
        elif result["status"] == "excluded":
            edge, end = self.interval
            check(bool(result["cover"]), "missing cover")
            for l, u, w in sorted(result["cover"]):
                check(l == edge and l <= u <= end and self.margin(l, u, w) > 0, "bad cover")
                edge = u
            check(edge == end, "incomplete cover")
        else:
            check(result["status"] == "unknown", "bad status")
