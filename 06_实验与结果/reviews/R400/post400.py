"""After unblinding only: were the generator's scalar filters enough? Was the hull gap real?"""
import json

import numpy as np

from trial import HERE, blind, Scene
from explain83 import _lp, boxes, Problem
from explain83_bounds import S, grid


def one_pixel(p):
    n = len(p.scene.eye)
    for i in range(n):
        for sign in (1, -1):
            w = [0]*n
            w[i] = sign
            if p.margin(*p.interval, w) > 0:
                return True
    # Conversely all-black to all-white interpolation at maximum opacity
    # intersects each box individually. A new colour may be used for every row.
    for row, (low, high) in zip(p.table(p.interval[1]), p.scene.obs, strict=True):
        if row[-1][1] > low+p.scene.eps[0] or sum(v[0] for v in row) < high-p.scene.eps[0]:
            raise ArithmeticError("single-row overlap unresolved")
    return False


def hull_overlap(p):
    """Construct and enclose actual mixture of two endpoint renderings."""
    l, u = p.interval
    a, d = p.floats(l)
    b, e = p.floats(u)
    k = a.shape[1]
    # Full grey box means only upper bounds are coupled to the mixing parameter.
    extra = np.column_stack((np.eye(2*k), np.r_[np.ones(k), -np.ones(k)]))
    z, _ = _lp(np.asarray(p.scene.case["image"]), p.scene.case["eps"],
               np.column_stack((a, b, e-d)), d, [(0., 1.)]*(2*k+1),
               (extra, np.r_[np.ones(k), np.zeros(k)]))
    if z is None or not 0 < z[-1] < 1:
        return False
    x = np.clip(z[:k]/(1-z[-1]), 0., 1.)
    y = np.clip(z[k:2*k]/z[-1], 0., 1.)
    t, r = float(z[-1]).as_integer_ratio()
    colors = [list(map(grid, np.r_[v, 1.])) for v in (x, y)]
    eps = p.scene.eps[0]
    for row1, row2, (o, h) in zip(p.table(l), p.table(u), p.scene.obs, strict=True):
        for side in (0, 1):
            v = sum(mass*sum(a[side]*b[side] for a, b in zip(row, c, strict=True))
                    for mass, row, c in zip((r-t, t), (row1, row2), colors, strict=True))
            if v < (h-eps)*r*S or v > (o+eps)*r*S:
                return False
    return True


if __name__ == "__main__":
    sealed = json.loads((HERE/"sealed.json").read_bytes())
    for x, row in zip(blind(), sealed["rows"], strict=True):
        scene = Scene(x)
        a, root = (row["arms"][k] for k in ("joint", "one_hull"))
        excluded, cheap, gaps = [], [], []
        for k, state in enumerate(a["states"]):
            if state != "excluded":
                continue
            i = k-1
            p = Problem(scene, i, next(boxes(x, i, "joint")))
            excluded.append(i)
            if one_pixel(p):
                cheap.append(i)
            if root["states"][k] == "unknown":
                gaps.append((i, hull_overlap(p)))
        print(x["id"], a["label"], "single-read exclusions", len(cheap), "/", len(excluded),
              "root mixture", gaps)
