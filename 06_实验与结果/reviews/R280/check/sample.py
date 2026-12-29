"""R280 独立抽点。只读已锁定校正对、参考和两种原视差，输出汇总 CSV。"""
import csv
import hashlib
import json
import math
import os
import statistics
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

for var in ("OMP", "OPENBLAS", "MKL", "BLIS", "NUMEXPR"):
    os.environ[var + "_NUM_THREADS"] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[2] / "records"
TREES = HERE.parents[4]
BASE = TREES / "dec29-polar/local/polar"
PHOTO = TREES / "dec29-real-init/local/polar_init/run/predictions"
HEIGHT, WIDTH = 1216, 1936
POINTS = tuple((96 + k * 192 + j, x)
               for k in range(6) for j in (0, 17, 39, 63)
               for x in (*range(400, 1904, 47), 1903))
METHODS = "QSP"


def require(flag, why):
    if not flag:
        raise ValueError(why)


@contextmanager
def checked(path, expected):
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "SHA-256")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            yield data


def field(data, key):
    a = data[key]
    require(a.shape == (HEIGHT, WIDTH), "grid")
    return a


def selected(data, key):
    a = field(data, key)
    return [a[y, x].item() for y, x in POINTS]


def read_pair(pair, lock):
    name = pair + ".npz"
    with checked(BASE / "run/inputs" / name, lock["input_sha256"]) as data:
        cam = tuple(field(data, name) for name in ("left", "right", "valid_left", "valid_right"))
        fb = float(data["K"][0, 0]) * float(data["baseline_m"].item())
        require(fb > 0, "camera")
    with checked(BASE / "run/predictions" / name, lock["sgbm_sha256"]) as data:
        s = selected(data, "disparity_px")
    with checked(PHOTO / name, lock["prediction_sha256"]) as data:
        p = selected(data, "disparity_px")
    return cam, fb, s, p


def centered(a):
    mean = math.fsum(a) / len(a)
    u = [v - mean for v in a]
    return u, math.sqrt(math.fsum(v * v for v in u))


def corr(cam, y, x, d):
    # 严格逐格，不使用图像库的插值表、滤波器或向量化矩恒等式。
    left, right, vl, vr = cam
    r = math.floor(x - d)
    frac = (x - d) - r
    if not (5 <= x < WIDTH - 5 and 5 <= y < HEIGHT - 5 and 5 <= r < WIDTH - 6):
        return "missing", None
    a, b = [], []
    for row in range(y - 5, y + 6):
        for i in range(-5, 6):
            if not (vl[row, x + i] and vr[row, r + i] and vr[row, r + i + 1]):
                return "missing", None
            a.append(math.sqrt(float(left[row, x + i]) / 4095))
            b0 = math.sqrt(float(right[row, r + i]) / 4095)
            b1 = math.sqrt(float(right[row, r + i + 1]) / 4095)
            b.append((1 - frac) * b0 + frac * b1)
    if not any(a) or not any(b):
        return "zero", None
    ua, la = centered(a)
    ub, lb = centered(b)
    if min(la, lb) / 11 < 2 / 255:
        return "low", None
    val = math.fsum(m * n for m, n in zip(ua, ub, strict=True)) / (la * lb)
    require(abs(val) <= 1 + 1e-12, "correlation")
    return "valid", val


def summarize(pair, light, cam, eligible):
    status = {key: Counter() for key in METHODS}
    values = {key: [] for key in METHODS}
    common = 0
    for y, x, ds in eligible:
        valid = 0
        for key, d in zip(METHODS, ds, strict=True):
            state, val = corr(cam, y, x, d)
            status[key][state] += 1
            if state == "valid":
                valid += 1
                values[key].append(val)
        common += valid == 3
    for key in METHODS:
        a, counts = values[key], status[key]
        require(counts.total() == len(eligible) and common <= len(a), "partition")
        yield dict(pair=pair, light=light, method=key, planned=len(POINTS), n=len(eligible),
                   missing=counts["missing"], zero=counts["zero"], low=counts["low"],
                   valid=len(a), lt03=sum(v < 0.3 for v in a),
                   median=format(statistics.median(a), ".17g") if a else "", common=common)


def station_rows(station, ref, locks):
    with checked(BASE / "eval" / (station + ".npz"), ref["reference_sha256"]) as data:
        q, z, d = (selected(data, key) for key in ("q", "depth_m", "disparity_px"))
    keys = (station + "_30", station + "_270")
    views = [read_pair(pair, locks[pair]) for pair in keys]
    require(views[0][1] == views[1][1], "camera consistency")
    for source, pair in enumerate(keys):
        cam, fb, s, p = views[source]
        eligible = []
        for i, (y, x) in enumerate(POINTS):
            require(math.isfinite(s[i]) == math.isfinite(p[i]), "prediction support")
            if q[i]:
                require(cam[2][y, x] and z[i] > 0 and d[i] > 0 and
                        abs(d[i] - fb / z[i]) <= 1e-12 * (fb / z[i]), "Q geometry")
                if math.isfinite(s[i]):
                    require(s[i] > 0 and p[i] > 0, "positive disparity")
                    eligible.append((y, x, (d[i], s[i], p[i])))
        yield from summarize(pair, "same", cam, eligible)
        yield from summarize(pair, "swap", views[1 - source][0], eligible)


def main():
    require(len(set(POINTS)) == len(POINTS) == 792, "sampling")
    refs = json.loads((RECORDS / "E042/scores.json").read_text("utf-8"))
    locks = json.loads((RECORDS / "E044/predictions.json").read_text("utf-8"))["views"]
    rows = [row for station in "ABC" for row in station_rows(station, refs[station], locks)]
    require(len(rows) == 36, "row count")
    with (HERE / "sample.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("R280 抽点通过", len(POINTS) * 6, "格次，主域", sum(r["n"] for r in rows[::6]))


if __name__ == "__main__":
    main()
