"""独立用二分反投影和极点枚举复核节点，再读回两张小表检查概率与不等式。"""

import csv
import json
from itertools import product
from pathlib import Path
from statistics import NormalDist

from finite import Camera, SHAPES, np, certify
from null_fixed import regression
from simulate import THETA, cases, guided

HERE = Path(__file__).resolve().parent
NORMAL = NormalDist()
# 与主函数分开构造 625×4 个子点，使用复数表示平面旋转。
OFFSETS = np.array([complex(i, j) for i, j in product([-0.125, 0.125], repeat=2)])
SAMPLES = (
    np.array([complex(i / 2, j / 2) for j in range(-12, 13) for i in range(-12, 13)])[:, None]
    + OFFSETS
)


def basis(q):
    return np.column_stack(
        [
            v.mean(axis=1)
            for v in (
                np.ones(q.shape),
                np.sin(q.real * 1.35),
                np.cos(q.real * 1.35),
                np.sin(q.imag * 1.65),
                np.cos(q.imag * 1.65),
            )
        ]
    )


def matrix(p, angle, d, shape):
    q = SAMPLES * np.exp(1j * angle) + complex(*p)
    if shape is None:
        return basis(q)
    cx, cy, s = shape
    d = complex(*d)
    lo, hi = np.zeros(q.shape), np.ones(q.shape)
    for _ in range(54):
        mid = (lo + hi) / 2
        pred = np.exp(-abs(q - mid * d - complex(cx, cy)) ** 2 / (2 * s * s))
        lo, hi = np.where(pred >= mid, mid, lo), np.where(pred < mid, mid, hi)
    return basis(q - d * (lo + hi) / 2)


def check_vertices(direct):
    c = Camera(azimuth=37.0, cuts=(1, 1, 1, 1, 1))
    guide = guided(c) if not direct else basis(SAMPLES) @ THETA
    r = certify(guide, c, direct)
    w = r["w"]
    est, rad = r["box"][:2]
    coef = est + np.array(list(product([-1, 1], repeat=5))) * rad
    ref = coef @ basis(SAMPLES).T if not direct else 0.0
    gain = [1 - c.gain, 1 + c.gain]
    offset = [-c.bias, c.bias]
    endpoints = np.array(
        [
            a * (c.view() + c.tangent * np.array(t))
            for a in (c.lo, c.hi)
            for t in product([-1.0, 1.0], repeat=2)
        ]
    )
    worst_diff = 0.0
    count = 0
    for pit in (False, True):
        candidates = []
        ranges = list(zip(endpoints.min(axis=0), endpoints.max(axis=0))) if pit else [(0.0,), (0.0,)]
        for px, py, omega, dx, dy in product(
            *([(-c.shift, c.shift)] * 2), (-c.roll, c.roll), *ranges
        ):
            for s in (SHAPES if pit else [None]):
                arr = coef @ matrix([px, py], omega, [dx, dy], s).T
                for g, b in product(gain, offset):
                    candidates.append((g * arr + b - ref) @ w.T)
                    count += len(coef)
        scores = np.vstack(candidates)
        actual = scores.min(axis=0) if pit else scores.max(axis=0)
        want = r["h1" if pit else "h0"]["grid"]
        diff = abs(actual - want).max()
        assert diff < 1.0e-12
        worst_diff = max(worst_diff, diff)
    return count, worst_diff


def check_tables():
    specs = dict(cases())
    observed = {}
    count = 0
    for direct, file in enumerate(("bounds.csv", "direct.csv")):
        with (HERE / file).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == (15 if direct else 19)
        for row in rows:
            count += 1
            key = row["case"]
            c = specs[key]
            value = lambda k: float(row[k])
            alpha = 0.05 if row.get("design") == "prior" else 0.048
            sigma = c.new if direct else np.sqrt(c.new**2 + 2 * c.ref**2)
            gap = value("B1") - value("B0")
            assert abs(gap - value("gap")) < 1.0e-10
            assert value("off_max0") <= value("B0") + 1.0e-12
            assert value("off_min1") >= value("B1") - 1.0e-12
            assert int(row["reject"]) == (gap <= 0)
            bound = NORMAL.cdf(gap / sigma - NORMAL.inv_cdf(1 - alpha)) if gap > 0 else 0.0
            assert abs(bound - value("lower")) < 1.0e-10
            if not direct:
                assert value("res_m") < 1.0e-12
                ray = c.view()
                d = c.lo * (ray - np.clip(ray, -c.tangent, c.tangent))
                if value("scale") < 0:
                    assert max(abs(d)) <= 4 * c.shift and np.linalg.norm(d) <= 4 * c.warp
                    dist = 0.0
                else:
                    p = (value("scale") / 2) * d
                    assert max(abs(p)) <= c.shift
                    s = SHAPES[int(row["shape_id"])]
                    dist = np.linalg.norm(
                        (matrix(p, 0.0, d, s) - matrix(-p, 0.0, d * 0, None)) @ THETA
                    )
                assert abs(dist - value("pair_norm")) < 1.0e-10
                observed[key] = dist
                assert (
                    abs(NORMAL.cdf(dist / c.new - NORMAL.inv_cdf(0.95)) - value("upper_raw"))
                    < 1.0e-10
                )
            upper = NORMAL.cdf(observed[key] / sigma - NORMAL.inv_cdf(1 - alpha))
            assert abs(upper - value("upper" if direct else "upper_diff")) < 1.0e-10
            assert bound <= upper + 1.0e-10
    saved = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))["null"]
    for name, group in regression().items():
        for key, val in group.items():
            assert abs(saved[name][key] - val) < 1.0e-12
    return count


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    for direct in (False, True):
        print("direct", direct, "vertices, max difference", check_vertices(direct))
    print("checked table rows", check_tables())
