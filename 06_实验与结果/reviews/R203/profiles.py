"""R203, conditional comparison from the already disclosed E034 summaries."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean, median

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E = Path("06_实验与结果")
ARCH = E / "replication/E034"
GEOM = Path("04_月球数据/pointing_evidence/geometry.json")
D4 = "I R90 R180 R270 M R90M R180M R270M".split()
W = (128, 64)
K, TAU = range(-7, 8), range(-48, 49)
N = len(K)
TRAIN = tuple(tuple(j for j in range(N) if abs(i-j) > 1) for i in range(N))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def inputs():
    # No discovery or globbing, no private inputs. Fingerprint normalized LF texts.
    digest = hashlib.sha256()
    files = 0

    def get(path):
        nonlocal files
        data = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.as_posix().encode() + b"\0" + hashlib.sha256(data).digest())
        files += 1
        return data.decode("utf-8")

    geometry = json.loads(get(GEOM))
    check([p["k"] for p in geometry["centers_0m"]] == list(K), "center order")
    records = {}
    for rec in csv.DictReader(io.StringIO(get(E / "records/E034/trials.csv"))):
        key = int(rec["width_m"]), rec["method"], int(rec["k"])
        check(key not in records, key)
        records[key] = rec
    check(set(records) == set(product(W, D4, K)), "missing reference row")
    panels, support = {}, {}
    for w, k in product(W, K):
        name = f"k{k+7:02d}_w{w:03d}.json"
        p = json.loads(get(ARCH / "panels" / name))
        s = json.loads(get(ARCH / "support" / name))
        check(all((q["k"], q["width"]) == (k, w) for q in (p, s)), name)
        check([r["t"] for r in p["rows"]] == list(TAU), name)
        for r in p["rows"]:
            check(len(r["peak"]) == len(D4), name)
            for peaks in r["peak"]:
                check(len(peaks) == 3, name)
                for group, count, size in zip(peaks, r["counts"][2:] + r["counts"][:2],
                                              (3, 4, 4), strict=True):
                    check(bool(group) == (count > 0), (name, count))
                    if group:
                        check(len(group) == size and 1 <= group[1] <= count, name)
                        check(all(x is None or -1.000000001 <= x <= 1.000000001
                                  for x in group[2:]), name)
        panels[w, k], support[w, k] = p, s["support"]
    return geometry, panels, support, records, dict(files=files, sha256=digest.hexdigest())


@dataclass(frozen=True)
class Point:
    tau: int
    joint: float
    height: float | None
    from7: float | None
    from6: float | None
    gap: float | None
    valid: bool
    score: float
    witness: bool
    disjoint: bool | None


def point(tau, peak, supp, m):
    j, a, b = peak
    p, q = a[3] if a else None, b[3] if b else None
    valid = p is not None and q is not None
    gap = abs(a[0]-b[0]) if a and b else None
    score = min(p, q) if valid else -1.
    witness = valid and min(a[2], b[2], score) >= .96 and gap <= 4
    info = supp.get(str(tau))
    disjoint = None
    if info is not None:
        cells = [info[phase][m][cam] for phase in ("7", "6") for cam in (0, 1)]
        disjoint = all(c["n"] > 0 and c["any_native"] == c["any_points"] == 0
                       for c in cells)
    return Point(tau, j[2] if j else -1., j[0] if j else None, p, q, gap,
                 valid, score, witness, disjoint)


def table(panels, support, w, method):
    m = D4.index(method)
    return [[point(r["t"], r["peak"][m], support[w, k], m)
             for r in panels[w, k]["rows"]] for k in K]


def rounded_fraction(num, den):
    # divmod gives nonnegative remainder, also for negative numerators.
    q, r = np.divmod(num, den)
    return q + ((r*2 > den) | ((r*2 == den) & (q % 2 == 1)))


def candidates(g, model):
    # Order is the full deterministic tie break, scores never enter this grid.
    endpoints = sorted(product(TAU, repeat=2),
                       key=lambda p: (abs(p[1]-p[0]), max(map(abs, p)),
                                      sum(map(abs, p)), *p))
    if model == "constant":
        endpoints = [(a, b) for a, b in endpoints if a == b]
    ends = np.array(endpoints, dtype=np.int64)
    a, b = ends[:, :1], ends[:, 1:]
    if model in ("constant", "north"):
        t = rounded_fraction(14*a + (b-a)*np.arange(N), 14)
    else:
        check(model in ("A2", "A1", "shuffle"), model)
        field = "v1" if model == "A1" else "v2"
        v = np.array([p[field] for p in g["centers_0m"]])
        check(np.all(np.diff(v) > 0), "check row order")
        s = (v-v[0]) / (v[-1]-v[0])
        if model == "shuffle":
            s = s[np.arange(N)*7 % N]
        t = np.rint(a + (b-a)*s)
    check(t.min() == -48 and t.max() == 48, model)
    check(np.all(t[:97] == a[:97]) and np.all(a[:97] == b[:97]), "nesting")
    return ends, t.astype(np.int16) + 48


def fit(joint, grid):
    """Uses only the training-window objectives. No held scores in tie breaks."""
    ends, indices = grid
    out = []
    for i, train in enumerate(TRAIN):
        train_values = joint[list(train), indices[:, train]]
        obj = np.median(train_values, axis=1)
        p = int(np.argmax(obj))
        best = float(obj[p])
        t = int(indices[p, i])
        profile = np.full(97, -np.inf)
        np.maximum.at(profile, indices[:, i], obj)
        # Every held offset is reachable via a constant predictor.
        check(np.isfinite(profile).all(), "missing constant")
        out.append(dict(a=int(ends[p, 0]), b=int(ends[p, 1]),
                        tau=t-48, objective=best, ties=int((obj == best).sum()),
                        options=tuple(int(j)-48 for j in np.flatnonzero(profile == best)),
                        near=int((best-profile <= .001).sum()),
                        margin=best-float(np.delete(profile, t).max())))
    return out


def verify_constant(data, records, w, method):
    peaks, choices = data
    error = 0.
    for i, k in enumerate(K):
        c = choices[i]
        x = peaks[i][c["tau"]+48]
        rec = records[w, method, k]
        for field, actual in dict(train=len(TRAIN[i]), hold_tau=x.tau,
                                  hold_ties=c["ties"], hold_tested=x.valid,
                                  hold_witness=x.witness, hold_high=x.joint >= .96,
                                  hold_disjoint=x.disjoint).items():
            check(actual == int(rec[field]), (w, k, method, field, actual, rec[field]))
        for field, actual in dict(hold_objective=c["objective"], hold_joint=x.joint,
                                  hold_score=x.score, hold_a_test=x.from7,
                                  hold_b_test=x.from6, hold_gap=x.gap).items():
            if actual is None:
                check(rec[field] == "NA", (w, k, method, field))
            else:
                e = abs(actual-float(rec[field]))
                check(e <= 1e-9, (w, k, method, field, e))
                error = max(error, e)
    return error


def baseline(g, panels, support, records):
    ref, err = {}, 0.
    grid = candidates(g, "constant")
    for w, m in product(W, D4):
        peaks = table(panels, support, w, m)
        joint = np.array([[x.joint for x in row] for row in peaks])
        choices = fit(joint, grid)
        err = max(err, verify_constant((peaks, choices), records, w, m))
        ref[w, m] = peaks, joint, choices
    return ref, err


def select(row, t):
    return row[t+48]


def summary_for_fold(w, m, i, model, row, base, fit_i):
    def bounds(choice):
        scores = [select(row, t).score for t in choice["options"]]
        return min(scores), max(scores)

    c, f = select(row, base["tau"]), select(row, fit_i["tau"])
    check(fit_i["objective"] >= base["objective"], "nested class")
    clo, chi = bounds(base)
    flo, fhi = bounds(fit_i)
    order = sorted(row, key=lambda x: (-x.joint, abs(x.tau), x.tau))
    own = order[0]
    rival = next(x for x in order if abs(x.tau-own.tau) >= 2)
    return dict(width_m=w, method=m, model=model, k=i-7, train=len(TRAIN[i]),
                const_tau=c.tau, const_obj=base["objective"], const_ties=base["ties"],
                const_score=c.score, const_valid=int(c.valid),
                a=fit_i["a"], b=fit_i["b"], drift=fit_i["b"]-fit_i["a"],
                tau=f.tau, obj=fit_i["objective"], train_gain=fit_i["objective"]-base["objective"],
                ties=fit_i["ties"], options="|".join(map(str, fit_i["options"])),
                near=fit_i["near"], margin=fit_i["margin"], joint=f.joint,
                h=f.height, from7=f.from7, from6=f.from6, gap=f.gap,
                valid=int(f.valid), score=f.score, gain=f.score-c.score,
                high=int(f.joint >= .96), witness=int(f.witness),
                support=None if f.disjoint is None else int(f.disjoint),
                gain_min=flo-chi, gain_max=fhi-clo, own_tau=own.tau,
                own_joint=own.joint, own_h=own.height, own_gap=own.gap, alt_tau=rival.tau,
                alt_loss=own.joint-rival.joint, alt_h=rival.height)


def aggregate(rows):
    w, m, model = (rows[0][s] for s in ("width_m", "method", "model"))
    gains = [r["gain"] for r in rows]
    common = [r["gain"] for r in rows if r["valid"] and r["const_valid"]]
    return dict(width_m=w, method=m, model=model, n=len(rows),
                mean_train_gain=mean(r["train_gain"] for r in rows),
                train_up=sum(r["train_gain"] > 0 for r in rows),
                const_score=mean(r["const_score"] for r in rows), score=mean(r["score"] for r in rows),
                gain=mean(gains), median=median(gains), up=sum(x > 0 for x in gains),
                flat=gains.count(0), down=sum(x < 0 for x in gains), common=len(common),
                common_gain=mean(common) if common else None,
                lost=sum(r["const_valid"] > r["valid"] for r in rows),
                restored=sum(r["const_valid"] < r["valid"] for r in rows),
                changed=sum(r["const_tau"] != r["tau"] for r in rows),
                high=sum(r["high"] for r in rows), witness=sum(r["witness"] for r in rows),
                no_key=sum(r["support"] is None for r in rows),
                reuse=sum(r["support"] == 0 for r in rows),
                tie_folds=sum(r["ties"] > 1 for r in rows),
                tie_multi=sum("|" in r["options"] for r in rows),
                near_multi=sum(r["near"] > 1 for r in rows),
                gain_min=mean(r["gain_min"] for r in rows),
                gain_max=mean(r["gain_max"] for r in rows),
                positive_slopes=sum(r["drift"] > 0 for r in rows),
                zero_slopes=sum(r["drift"] == 0 for r in rows),
                negative_slopes=sum(r["drift"] < 0 for r in rows),
                edge=sum(max(abs(r["a"]), abs(r["b"])) == 48 for r in rows))


def compare(g, ref):
    folds, groups = [], []
    for model in ("A2", "north", "A1", "shuffle"):
        grid = candidates(g, model)
        for (w, method), (peaks, joint, const) in ref.items():
            choices = fit(joint, grid)
            rows = [summary_for_fold(w, method, i, model, peaks[i], const[i], choices[i])
                    for i in range(N)]
            groups.append(aggregate(rows))
            folds.extend(rows)
    return folds, groups


def decision(groups):
    tests = {}
    for w in W:
        orig, *wrong = [r for r in groups if r["model"] == "A2" and r["width_m"] == w]
        check(orig["method"] == "I" and len(wrong) == 7, "order")
        rival = max(wrong, key=lambda r: r["gain"])
        keep = (orig["gain"] > 0 and orig["common"] > 0 and orig["common_gain"] > 0
                and orig["gain"] > rival["gain"])
        tests[str(w)] = dict(role="primary" if w == 128 else "diagnostic",
                             gain=orig["gain"], common=orig["common"],
                             common_gain=orig["common_gain"], strongest=rival["method"],
                             strongest_gain=rival["gain"], retain=keep)
    return tests
