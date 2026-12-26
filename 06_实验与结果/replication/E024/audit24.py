"""Owner side only. Verify anonymous extrema independently, then the true branch."""
from fractions import Fraction as F
from math import isqrt

import numpy as np
from paired_batch.public import require
from shape_continuum import estimate
from shape_continuum.kernel import close, graph
from shape_evidence import certify
from shape_evidence.support import (CENTERS, INNER, RING, J, T as OLD, Support, ticks as original_ticks)
from model24 import T, METHODS, ticks

K = OLD//T
Y, X = np.indices((33, 33))
XY = np.arange(1089).reshape(33, 33)


def delta(q):
    q = q.reshape(33, 33)
    return q[:, J]-q[:, [16]]


def close_pair(l, h, index):
    # E019 separable min-plus recursion in place of R068's sparse Dijkstra.
    m = graph("soft")
    a, c = l.copy(), h.copy()
    for bound, reverse in ((a, True), (c, False)):
        sign = -1 if reverse else 1
        v = close((bound[index]*K*sign)[None], m, reverse).ravel()
        require(not (v % K).any(), "non-integral closure")
        bound[index] = sign*(v//K)
    return a, c


def equal(expected, key, a, c, extra=None):
    require(key in expected, "missing live branch")
    b = expected.pop(key)
    lo = a.reshape(33, 33)[:, J]-c.reshape(33, 33)[:, [16]]
    hi = c.reshape(33, 33)[:, J]-a.reshape(33, 33)[:, [16]]
    if extra is not None:
        l, h = [v.reshape(33, 33) for v in extra]
        lo = np.maximum(lo, l[:, J]-h[:, [16]])
        hi = np.minimum(hi, h[:, J]-l[:, [16]])
    for x, y in zip((a, c, lo.ravel(), hi.ravel()), (b.a, b.c, b.low, b.high), strict=True):
        require(np.array_equal(x, y), "branch endpoint or directed contrast")


def endpoints(result):
    """Independently reconstruct all 50 branches, including reasons for exclusion."""
    maps = result.maps
    z = ticks(maps["initial"]).astype(np.int64)
    lo, hi = ticks(maps["lower"])-z, ticks(maps["upper"])-z
    p, q = ticks(maps["zero_lower"], 5)-z-4, ticks(maps["zero_upper"], 5)-z+4
    expected = {k: {b.key: b for b in bs} for k, bs in result.branches.items()}
    require(all(len(bs) == len(expected[k]) for k, bs in result.branches.items()), "duplicate branch")
    slots = [(33*y+x, row) for y, line in enumerate(result.linked.rows)
             for x, row in enumerate(line) if len(row) > 1]
    ranges = {}
    for s in (-1, 1):
        low, high = np.minimum(s*lo, s*hi), np.maximum(s*lo, s*hi)
        if high.min() < 0:
            continue
        for x, y in CENTERS:
            key = s, x, y
            ext = (np.maximum(abs(X-x), abs(Y-y)) >= 13).ravel()
            if np.any(low[ext] > 0):
                continue
            region = XY[y-13:y+14, x-13:x+14].ravel()
            a, c = close_pair(np.maximum(low, 0), np.where(ext, 0, high), region)
            if (a > c).any():
                continue
            equal(expected["soft"], key, a, c)
            # Intersect all unary slots with the current box, then recompute
            # the entire closure. Iterate to the least and greatest feasible fields.
            while True:
                changed = False
                for k, parts in slots:
                    bounds = [sorted((s*(i-z[k]), s*(j-z[k]))) for i, j in parts]
                    kept = [(max(l, a[k]), min(h, c[k])) for l, h in bounds if l <= c[k] and h >= a[k]]
                    if not kept:
                        a[k] = c[k]+1
                        break
                    v, w = min(i for i, j in kept), max(j for i, j in kept)
                    if v != a[k] or w != c[k]:
                        a[k], c[k] = v, w
                        changed = True
                if not changed or (a > c).any():
                    break
                a, c = close_pair(a, c, region)
                if (a > c).any():
                    break
            if (a > c).any():
                continue
            equal(expected["holes"], key, a, c)
            l, h = close_pair(np.minimum(s*p, s*q), np.maximum(s*p, s*q), region)
            # Keep the signed offset e=s*(d1-d0), opposite to geometry68's auxiliary.
            start, end = max(-32, int((l-c).max())), min(32, int((h-a).min()))
            if start > end or (l > h).any():
                continue
            a0, c0 = np.maximum(a, l-end), np.minimum(c, h-start)
            equal(expected["shift"], key, a0, c0, (l, h))
            ranges[key] = (start, end)
    require(not any(expected.values()) and ranges, "unexplained extra branch")
    return ranges


def supports(branches):
    def oriented(b):
        if b.s == 1:
            return b.a, b.c, b.low, b.high
        return -b.c, -b.a, -b.high, -b.low
    fields = [op(x, axis=0).astype(np.int64).reshape(33, -1)*K for op, x in
              zip((np.min, np.max, np.min, np.max), zip(*(oriented(b) for b in branches)), strict=True)]
    caps = {(b.s, CENTERS.index((b.x, b.y))): b.cap()*K for b in branches}
    return Support(*fields, caps)


def anonymous(result, cert):
    """No group, true sign, center, texture, offset or other scene in this function."""
    ranges = endpoints(result)
    maps = result.maps
    legacy = estimate(maps["initial"], maps["lower"], maps["upper"], family="soft")
    z = original_ticks(maps["initial"])
    old, new = [supports(result.branches[k]) for k in ("soft", "shift")]
    require(legacy.height_m.tobytes() == maps["soft"].tobytes() and legacy.support.branches == old.branches
            and legacy.certified_optimum, "E019 comparator drift")
    ratios = {}
    for name, sup in zip(METHODS, (old, new, new), strict=True):
        v = original_ticks(maps[name])-z
        if name != "shift_fixed":
            require(certify(v, z, sup), "no tight path to the farthest action")
        else:
            require(np.array_equal(maps[name], maps["soft"]), "fixed action changed")
        for action, l, h in ((v, sup.low, sup.high), (delta(v), sup.dl, sup.dh)):
            require(((action >= np.minimum(h, 0)) & (action <= np.maximum(l, 0))).all(), "unsafe action")
        fractions = []
        for (s, i), cap in sup.branches.items():
            num = int(v[INNER[i]].sum())*s
            require(0 <= num <= cap and not v[RING[i]].any(), "disk or ring")
            if cap:
                fractions.append(F(num, cap))
            else:
                require(not v.any(), "zero cap with motion")
        require(fractions and min(fractions) == F(*cert["methods"][name]["fraction"]), "hidden-center bound")
        ratios[name] = min(fractions)
    require(legacy.guaranteed_fraction == ratios["soft"] <= ratios["shift_fixed"] <= ratios["shift"],
            "certificate order")
    return ratios, ranges


def _contains(scan, values, scale=1):
    for line, row in zip(scan.rows, values, strict=True):
        for parts, val in zip(line, row, strict=True):
            require(any(lo*scale <= val <= hi*scale for lo, hi in parts), "truth in a scan hole")


def membership(result, record, ranges):
    """After sealing: check the actual generator, both scans and every true signed branch."""
    meta = record["metadata"]
    x, y = meta["center_xy"]
    u, w = meta["satellite_xy"]
    sign = -1 if record["level"].endswith("_pit") else 1
    z = ticks(result.maps["initial"]).astype(np.int64).reshape(33, 33)
    t = ticks(record["truth_m"]).astype(np.int64).reshape(33, 33)
    b, p, q = meta["plane_64"]
    require(np.array_equal(z, 4*(b+p*(X-16)+q*(Y-16))) and abs(b) <= 16
            and abs(p) in (1, 2) and abs(q) in (1, 2), "initial plane")
    mode = meta["shape"]
    r, k, weight, size = [meta[n] for n in ("radius_m", "cap_radius_m", "main_weight_64",
                                           "satellite_radius_m")]
    require((x, y) in CENTERS and mode in ("square", "disk") and max(abs(x-u), abs(y-w)) <= 3
            and 11 <= r <= 13 and k in (2, 3) and 10 <= weight <= 12 and 4 <= size <= 6, "family")
    def radius(a, b, square):
        if square:
            return np.maximum(abs(X-a), abs(Y-b))
        return np.array([isqrt(int(v)) for v in ((X-a)**2+(Y-b)**2).flat]).reshape(X.shape)
    main = weight*np.clip(r-radius(x, y, mode == "square"), 0, r-k)
    extra = (14-weight)*np.maximum(0, size-radius(u, w, mode != "square"))
    f = sign*(t-z)
    d = radius(x, y, True)
    require(np.array_equal(f, (main+extra)*4) and not f[d >= 13].any() and f.min() >= 0,
            "wrong true terrain or support")
    for plane, center in ((f, x), (f.T, y)):
        step = np.diff(plane, axis=1)
        require(abs(step).max() <= 56 and step[:, :center].min() >= -16 and step[:, center:].max() <= 16,
                "soft shape trend")
    a = f[y-12:y+13, x-12:x+13]
    orbit = [r for i in range(4) for r in (np.rot90(a, i), np.rot90(a, i).T)]
    tol = 4*np.clip(36-4*d[y-12:y+13, x-12:x+13], 8, 24)
    require((np.ptp(orbit, axis=0) <= tol).all() and abs(np.diff(t, axis=1)).max() <= 64, "D4 or slope")
    d0, d1 = meta["shifts_128"]
    require(all(type(i) is int and 1 <= abs(i) <= 8 for i in (d0, d1)), "camera shifts")
    mu, delta_t = d0+d1, 2*(d1-d0)
    # H(i)=t(i-mu)+delta, evaluated exactly in 1/65536 m, using the
    # original affine extension where the 33-column array ends.
    prev = np.column_stack((z[:, 0]-4*p, t[:, :-1]))
    nxt = np.column_stack((t[:, 1:], z[:, -1]+4*p))
    centered = (t+delta_t)*256+abs(mu)*((prev if mu > 0 else nxt)-t)
    require(abs(centered-(t+delta_t)*256).max() <= 4*256, "shift transport")
    _contains(result.linked, t)
    _contains(result.zero, centered, 256)
    key = (sign, x, y)
    require(key in ranges and ranges[key][0] <= sign*delta_t <= ranges[key][1], "true shift removed")
    for branches in result.branches.values():
        true = [b for b in branches if b.key == key]
        require(len(true) == 1, "true center/sign lost")
        h = true[0]
        r = f.ravel()
        df = delta(f).ravel()
        require(((h.a <= r) & (r <= h.c)).all() and ((h.low <= df) & (df <= h.high)).all(),
                "true branch excluded")
    return (x, y)
