"""R230 只复用 R221 合成通道。全区间网格与标量搜索均为数值核查。"""
from pathlib import Path
import csv
import sys
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
REVIEWS = HERE.parent
sys.path.insert(0, str(REVIEWS / "R221"))
import engine

SEG = (slice(0, 49), slice(49, 85), slice(None))
EPS = 1e-9
# 端点内侧加密，捕捉落在第一或最后半格内的极小值。
GRID = np.sort(np.r_[np.linspace(-.8, .8, 65), -.799999, .799999])
FIELDS = "run j material candidate phase d beta rms choice reason winner second rec_a rec_b interior".split()


def cases():
    with (REVIEWS / "R229" / "pairs.csv").open(encoding="utf-8-sig", newline="") as f:
        keys = [(int(r["j"]), r["material"]) for r in csv.DictReader(f)
                if r["run"] == "locked" and r["choice"] in engine.NAMES[1:5]]
    if sorted(keys) != sorted((j, m) for j in range(12) for m in ("plain", "plus", "minus")):
        raise ValueError("R229 sample")
    return sorted(keys)


def rms(x):
    return float(np.sqrt(x @ x / x.size))


def search(channels):
    left, unit1, unit2, right = channels
    fixed = left - np.log(unit1[:, 1]) + np.log(unit2[:, 1])

    @lru_cache(None)
    def difference(d):
        return fixed - right(np.array((d, 0.0)))

    def profile(d, part):
        raw = difference(float(d))[part]
        beta = float(raw.mean())
        return rms(raw - beta), float(d), beta

    result = []
    for section in SEG:
        values = np.array([profile(d, section)[0] for d in GRID])
        if not np.isfinite(values).all():
            raise ArithmeticError("non-finite grid")
        local = np.flatnonzero((values[1:-1] <= values[:-2]) &
                               (values[1:-1] <= values[2:])) + 1
        options = [profile(d, section) for d in (GRID[0], GRID[-1])]
        for index in local:
            lo, hi = GRID[index-1], GRID[index+1]
            opt = minimize_scalar(lambda t: profile(t, section)[0], bounds=(lo, hi),
                                  method="bounded", options={"xatol": 1e-13})
            if not opt.success or not np.isfinite(opt.fun):
                raise ArithmeticError("scalar solver")
            options.append(min(profile(opt.x, section), profile(GRID[index], section)))
        floor = min(options)[0]
        cost, d, beta = min((z for z in options if z[0] <= floor + EPS), key=lambda z: z[1])
        raw = difference(d) - beta
        result.append(dict(d=d, beta=beta, rms=cost, interior=len(local),
                           rec_a=rms(raw[SEG[0]]), rec_b=rms(raw[SEG[1]])))
    return result


def evaluate(run, j, material):
    trial = engine.Trial(j, (1, 3), "big", 3 if run == "locked" else 5)
    order = range(5) if run == "locked" else reversed(range(5))
    fits = {engine.NAMES[i]: search(trial.anonymous(i, engine.MATS.index(material),
                                                    engine.LAWS.index("LS"))) for i in order}
    ranks = [sorted((entry[p]["rms"], name) for name, entry in fits.items()) for p in range(3)]
    wins = [r[0][1] for r in ranks]
    second = [r[1][0] for r in ranks]
    joint = fits[wins[2]][2]
    replay = [joint["rec_a"], joint["rec_b"]]
    flags = {
        "tie": any(r[1][0] <= EPS or r[1][0] - r[0][0] <= EPS for r in ranks),
        "disagree": len(set(wins)) > 1,
        "edge": any(abs(fits[w][p]["d"]) >= .76 for p, w in enumerate(wins)),
        "absolute": max(replay) > .008,
        "ratio": any(v > s / 2 for v, s in zip(replay, second[:2])),
    }
    reason = "+".join(k for k, v in flags.items() if v)
    choice = "reject" if reason else wins[2]
    for name, entries in fits.items():
        for p, entry in enumerate(entries):
            yield dict(run=run, j=j, material=material, candidate=name, phase="abj"[p],
                       choice=choice, reason=reason, winner=wins[p], second=second[p], **entry)


def main():
    import io
    import hashlib
    import json
    import math
    # Read-only adapter, added after the independent search. No primary fit
    # parameter or optimiser output enters evaluate().
    keys = cases()
    rows = [row for run in ("locked", "dense") for j, m in keys
            for row in evaluate(run, j, m)]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".17g") if isinstance(v, float) else v
                         for k, v in row.items()})
    digest = hashlib.sha256(buf.getvalue().encode("ascii")).hexdigest()
    print("independent table", digest)
    if digest != "ef3e183878bd20f7236e41e69543d4a9cd884e3657b9cbcad7417d0a1a5c0643":
        print("Independent archive bytes differ on this platform. Check row tolerances.")

    def index(data, suffix):
        source = list(data)
        names = ["run", "j", "material"] + suffix
        result = {tuple(str(r[k]) for k in names): r for r in source}
        if len(source) != len(result):
            raise ValueError("duplicate keys")
        return result

    controls = index(rows, ["candidate", "phase"])
    archive = json.loads((HERE / "summary.json").read_bytes())
    tables = []
    for file in ["fits.csv", "decisions.csv"]:
        blob = (HERE / file).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(blob).hexdigest() != archive["sha256"][file]:
            raise ValueError("table hash "+file)
        tables.append(csv.DictReader(io.StringIO(blob.decode("ascii"))))
    fits = index(tables[0], ["candidate", "phase"])
    decisions = index(tables[1], [])
    if len(fits) != 1080 or set(fits) != set(controls) or len(decisions) != 72:
        raise ValueError("incomplete cases")
    # Post-comparison regression bounds. Near-flat minima have poor parameter agreement.
    limits = dict(d=1e-4, beta=1e-8, rms=1e-10, rec_a=2e-8, rec_b=2e-8)
    err = Counter()
    for key, got in controls.items():
        f, c = fits[key], decisions[key[:3]]
        p = key[-1]
        if (got["winner"], got["reason"], got["choice"]) != (
                c[p+"_winner"], c["reason"], c["choice"]):
            raise ValueError(("winner/reason", key))
        if not math.isclose(got["second"], float(c[p+"_second"]), rel_tol=0, abs_tol=1e-10):
            raise ValueError(("runner", key))
        for field, tol in limits.items():
            delta = abs(got[field] - float(f[field]))
            if not delta <= tol:
                raise ValueError((field, key, delta))
            err[field] = max(err[field], delta)
        if p == "j" and got["winner"] == key[-2]:
            for rec in ["rec_a", "rec_b"]:
                if not math.isclose(got[rec], float(c[rec]), abs_tol=2e-8, rel_tol=0):
                    raise ValueError(("joint replay", key))
    print("compared", len(controls), "max abs differences", dict(err))
    print(Counter((v["run"], v["choice"], v["reason"]) for v in decisions.values()))


if __name__ == "__main__":
    main()
