"""Gauss integration for one fixed image translation, no material sampling. Artificial model only."""

from pathlib import Path
import math
import numpy as np
import json
from functools import lru_cache
from numpy.polynomial.legendre import leggauss

v = np.array([0.356095814741958, -0.0211237861529046, 0.934210659531258])
s = np.array([0.432726467623967, 0.710621891590593, 0.554765113728225])
v /= np.linalg.norm(v)
s /= np.linalg.norm(s)
n0 = np.array([0.0, 63.0, -77.0]) / math.hypot(63, 77)
d0 = s @ n0
_, tn, c = d0 * n0 + math.sqrt(1 - 0.75**2 - d0**2) * np.array([0.0, -n0[2], n0[1]])
a = v[:2] / v[2]


@lru_cache(None)
def nodes(n):
    return leggauss(n)


def regions(R, delta, n):
    """Disjoint tiles in coordinates along and across translation. Label 0 original, 1 shifted, 2 shared."""
    t, w = nodes(n)
    lim = math.acos(delta / (2 * R))
    for left, right in [(-math.pi / 2, -lim), (-lim, lim), (lim, math.pi / 2)]:
        if right - left < 1e-12:
            continue
        theta = (right + left) / 2 + t * (right - left) / 2
        h = R * np.cos(theta)
        y = R * np.sin(theta)
        weights = w * h * (right - left) / 2 / (math.pi * R * R)
        for region, lo, hi in (
            (0, -h, np.minimum(h, delta - h)),
            (1, np.maximum(h, delta - h), delta + h),
            (2, delta - h, h),
        ):
            length = hi - lo
            if np.max(length) < 1e-12:
                continue
            assert np.min(length) > 0
            x = (lo + hi)[:, None] / 2 + length[:, None] * t / 2
            wt = (weights * length)[:, None] * w / 2
            yield region, x.flatten(), np.broadcast_to(
                y[:, None], x.shape
            ).flatten(), wt.flatten()


def radiance(x, y, side, rot, law):
    u = 32 * side + rot[0] * x - rot[1] * y
    w = rot[1] * x + rot[0] * y
    z = 0.0
    for _ in range(10):
        xx = u + a[0] * z
        yy = w + a[1] * z
        z = 2 * np.exp(-(xx * xx + yy * yy) / 2048)
    px = -xx * z / 1024
    py = -yy * z / 1024
    e = v[2] - v[0] * px - v[1] * py
    root = np.sqrt(1 + px * px + py * py)

    def lamp(east):
        i = c - tn * py - east * px
        if law == "II":
            return (i / root) / c, (i / (i + e)) * (c + v[2]) / c
        return (i / root), (i / (i + e))

    lo, hi = lamp(-0.75 * side), lamp(0.75 * side)
    assert np.all(hi[0] > lo[0]) and np.all(hi[1] > lo[1])
    return hi, lo


def eta(R, d):
    j = d / (2 * R)
    return 2 / math.pi * (math.asin(j) + j * math.sqrt(1 - j * j))


def area_model(R, delta, direction, law, n):
    rot = {"E": (1, 0), "N": (0, 1), "W": (-1, 0), "S": (0, -1)}[direction]
    model = []
    for side in (-1, 1):
        H = 0.0
        L = 0.0
        tot = np.zeros(3)
        for region, x, y, w in regions(R, delta, n):
            tot[region] += w.sum()
            hi, lo = radiance(x, y, side, rot, law)
            if region == 2:
                overlap = (*hi, *lo, w)
            elif region == int(side < 0):
                H += w @ np.minimum(*hi)
            else:
                L += w @ np.maximum(*lo)
        alpha = eta(R, delta)
        assert np.max(np.abs(tot - [alpha, alpha, 1 - alpha])) < 1e-12
        model.append((H, L, overlap))
    return model


def ratio(item, C):
    H, L, (h0, h1, l0, l1, w) = item
    q = 1.0
    for _ in range(25):
        a = h0 - q * l0
        b = h1 - q * l1
        first = a < b
        mass = w * np.where(np.minimum(a, b) < 0, C, 1.0)
        updated = (H + mass @ np.where(first, h0, h1)) / (
            C * L + mass @ np.where(first, l0, l1)
        )
        if abs(q - updated) < 1e-13:
            return updated
        q = updated
    raise ValueError("ratio did not converge")


def score(model, R, d, law, C):
    flat_C = C if law == "II" else C * (c + v[2])
    return (
        sum(math.log(ratio(m, C)) for m in model)
        - 2 * math.log1p(eta(R, d) * (flat_C - 1))
        - 0.08
    )


def zero(fun, lo, hi):
    assert fun(lo) > 0 and fun(hi) < 0
    for _ in range(25):
        mid = (lo + hi) / 2
        if fun(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def table(order, solve_d):
    rows = []
    for direct in "ENWS":
        for law in ("II", "I"):
            data = {}
            for R in (0.5, 2, 5, 8, 12, 16):
                model = area_model(R, 0.5, direct, law, order)
                for C in ([1.2, 1.5] if law == "II" else [1.5]):
                    data.setdefault(C, []).append(score(model, R, 0.5, law, C))
            cmax = zero(lambda C: score(model, 16, 0.5, law, C), 1.0, 5.0)
            dmax = (
                zero(
                    lambda delta: score(
                        area_model(16, delta, direct, law, order), 16, delta, law, 1.5
                    ),
                    0.0001,
                    6.0,
                )
                if solve_d
                else None
            )
            row = dict(
                direction=direct,
                law=law,
                margins=data,
                crossing_contrast=cmax,
                crossing_shift=dmax,
            )
            rows.append(row)
            if solve_d:
                print(
                    direct,
                    law,
                    {C: [round(x, 6) for x in V] for C, V in data.items()},
                    round(cmax, 7),
                    round(dmax, 7),
                )
    return rows


def record(path, data, abs_tol):
    """Write the first table, then compare all keys, lengths and values on reruns."""
    data = json.loads(json.dumps(data, default=float, allow_nan=False))
    if not path.exists():
        with path.open("x", encoding="utf8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
        return

    def compare(x, y):
        if isinstance(x, dict):
            assert x.keys() == y.keys()
            for name, value in x.items():
                compare(value, y[name])
        elif isinstance(x, list):
            for a, b in zip(x, y, strict=True):
                compare(a, b)
        elif isinstance(x, float):
            assert math.isclose(x, y, rel_tol=0.0, abs_tol=abs_tol), (x, y)
        else:
            assert x == y

    compare(data, json.loads(path.read_text("utf8")))


if __name__ == "__main__":
    assert __debug__
    allrows = {}
    for order in (64, 128, 256):
        allrows[order] = table(order, order != 256)
    for a0, b0 in ((64, 128), (128, 256)):
        diff = max(
            abs(y - z)
            for r, s0 in zip(allrows[a0], allrows[b0])
            for C in r["margins"]
            for y, z in zip(r["margins"][C], s0["margins"][C])
        )
        print(a0, b0, "max change M", diff)
    p = Path(__file__).with_name("quadrature.json")
    record(p, allrows, 2e-7)
