"""Audit the public E015 rows, every summary column, and the identity of each FD."""
import csv
import hashlib
from itertools import product
from math import fsum, isclose, log, sqrt, floor, ceil, isfinite
from pathlib import Path
import sys
import json
import io

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "05_算法代码/positive_splat"
BASE = HERE.parents[1] / "replication/E015"
HS = tuple(2.**-j for j in range(1, 6))
ALG = "ellipse ray spline prior affine quadratic short signed positive".split()
GROUPS = ("center", "area")
SCORES = {"smooth": ("target", "response"), "sharp": ("sharp", "raw_response")}
WHAT = ["estimated", "derivative"]
STATS = "active minimum negative effective sensitivity partition tangent_sum residual condition steps".split()
PIN = "9d78c1754d017ae1a50b708ee798f6a4ab81ea78f702c9a298769054055297d9"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load():
    receipt = json.loads((BASE / "receipt.json").read_bytes())
    for f, h in receipt["sources"].items():
        assert sha((SRC / f).read_bytes()) == h
    for f in ["fd.csv", "summary.csv", "rates.csv"]:
        assert sha((BASE / f).read_bytes()) == receipt["outputs"][f]
    raw = BASE / "raw_tables"
    parts = json.loads((raw / "tables.json").read_bytes())["trials.csv"]
    rows, digest = {}, hashlib.sha256()
    for ix, spec in enumerate(parts["parts"], start=1):
        path = raw / f"trials_{ix:02d}.csv"
        buf = path.read_bytes()
        assert sha(buf) == spec["sha256"] and spec["name"] == path.name
        assert len(buf.splitlines()) == 1 + spec["rows"]
        digest.update(buf if ix == 1 else buf.split(b"\n", 1)[1])
        for row in csv.DictReader(io.StringIO(buf.decode("ascii"))):
            k = (*(int(row[col]) for col in ("surface", "camera", "motion", "phase")),
                 float(row["h"]), row["group"], row["method"])
            assert k not in rows and not row["failure"]
            d = {col: float(row[col]) for col in (*SCORES["smooth"], *SCORES["sharp"], *WHAT, *STATS)}
            assert all(isfinite(x) for x in d.values())
            assert max(d["partition"], d["residual"]) <= 1.e-12 and d["tangent_sum"] < 1.e-8
            if row["method"] != "signed":
                assert d["minimum"] >= 0 and d["negative"] == 0
            if row["method"] == "positive":
                assert d["minimum"] > 0 and d["condition"] < 1.e14
            rows[k] = d
    assert PIN == digest.hexdigest() == receipt["outputs"]["trials.csv"] == parts["sha256"]
    assert len(rows) == receipt["rows"] == parts["rows"] == 19440
    assert rows.keys() == set(product(range(3), range(3), range(3), range(8), HS, GROUPS, ALG))
    return rows


def percentile(s, p):
    i = (len(s) - 1) * p
    return s[floor(i)] + (i - floor(i)) * (s[ceil(i)] - s[floor(i)])


def read(name):
    with (BASE / name).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def same(row, **checks):
    for k, val in checks.items():
        assert isclose(float(row[k]), val, rel_tol=1.e-12, abs_tol=1.e-15), (row, k, val)


def audit(rows):
    cells = {}
    for (*_, h, g, m), d in rows.items():
        cells.setdefault((g, h, m), []).append(d)
    groups = {}
    for x in read("summary.csv"):
        g, h, m = x["group"], float(x["h"]), x["method"]
        target, q = x["truth"], x["quantity"]
        k = g, target, q, m
        truth = SCORES[target][WHAT.index(q)]
        vals = cells[g, h, m]
        assert len(vals) == 216 and h not in groups.setdefault(k, {})
        for stat in STATS:
            same(x, **{stat: (min if stat == "minimum" else max)(r[stat] for r in vals)})
        err = sorted(abs(r[truth] - r[q]) for r in vals)
        rmse = sqrt(fsum(t*t for t in err) / len(vals))
        nz = [r for r in vals if abs(r[truth]) > 1.e-10]
        opp = sum(r[q] * r[truth] < 0 for r in nz)
        near = len(vals) - len(nz)
        same(x, n=216, failures=0, rmse=rmse, median=percentile(err, .5),
             maximum=err[-1], q95=percentile(err, .95), opposite=opp, near_zero=near,
             negative_count=sum(r["negative"] > 0 for r in vals))
        groups[k][h] = rmse, opp, near, max(r["condition"] for r in vals)
    assert len(groups) == 72 and all(len(s) == 5 for s in groups.values())
    rates = {}
    for x in read("rates.csv"):
        k = tuple(x[u] for u in ("group", "truth", "quantity", "method"))
        assert k not in rates
        d = groups[k]
        # Equally spaced log h, so the middle ordinate has coefficient zero.
        order = log(d[HS[-3]][0] / d[HS[-1]][0]) / log(4)
        last = d[HS[-1]][0]
        same(x, failures=0, order=order, final=last, sign_errors=sum(t[1] for t in d.values()),
             near_zero=sum(t[2] for t in d.values()), max_condition=max(t[3] for t in d.values()))
        rates[k] = order, last
    assert rates.keys() == groups.keys()
    v = rates["center", "smooth", "estimated", "positive"]
    d = rates["center", "smooth", "derivative", "positive"]
    assert v[0] >= 3.6 and d[0] >= 2.6
    assert d[1] < min(rates["center", "smooth", "derivative", m][1] for m in ("ellipse", "ray"))
    print("tables 19440, summaries 360, rates 72, positives", v, d)
    for g in GROUPS:
        for h in HS:
            sub = cells[g, h, "positive"]
            flip = [r for r in sub if abs(r["response"]) > 1.e-10 and r["response"] * r["derivative"] < 0]
            print(g, h, "smooth opposite", len(flip), "near",
                  sum(abs(r["response"]) <= 1.e-10 for r in sub),
                  "strongest true flipped", max((abs(r["response"]) for r in flip), default=0.))
    for key, row in rows.items():
        if key[-2:] == ("center", "positive") and abs(row["response"]) > 1.e-10 and row["response"] * row["derivative"] < 0:
            print("flipped", key[:-2], row["response"], row["derivative"], row["condition"])


def finite(rows):
    # Replay only the original estimator at the registered steps. This is a
    # provenance check. geometry.py supplies the independent derivative test.
    sys.path.insert(0, str(SRC))
    from study import fd_rows
    fd = read("fd.csv")
    fields = ["target", "sharp", *ALG]
    sel = {(int(x["motion"]), float(x["h"]), x["method"]): x for x in fd}
    assert len(sel) == len(fd) == 165 and sel.keys() == set(product(range(3), HS, fields))
    replay = fd_rows()
    assert len(replay) == 165
    for z in replay:
        v, h, m = z["motion"], z["h"], z["method"]
        x = sel[v, h, m]
        same(x, analytic=z["analytic"], fd=z["fd"], absolute=abs(float(x["fd"]) - float(x["analytic"])))
        key = m if m in ALG else "positive"
        column = {"target": "response", "sharp": "raw_response"}.get(m, "derivative")
        same(x, analytic=rows[1, 2, v, 2, h, "center", key][column])
    worst = max(fd, key=lambda x: float(x["absolute"]))
    assert float(worst["absolute"]) == json.loads((BASE / "receipt.json").read_bytes())["fd_max"] < 1.e-6
    print("FD replays", len(replay), "worst", worst)


if __name__ == "__main__":
    data = load()
    audit(data)
    finite(data)
