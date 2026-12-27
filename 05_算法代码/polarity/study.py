"""Recompute R200 with no external inputs. Commit sizes stay independent of image storage."""
import os
import sys
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
          "OMP_THREAD_LIMIT", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import csv
import io
import json
from time import perf_counter
import numpy as np
import psutil
import estimate as est
from forward import D, THETA, cases

LINEAR = est.METHODS[:-3]
SIGNED = ("positive", "negative")


def need(q, msg):
    if not q:
        raise ArithmeticError(msg)


def included(o, truth):
    return any(lo-1e-12 <= truth <= hi+1e-12 for lo, hi in o["intervals_m"])


def inspect(row, algebra):
    a, b = row["a"], row["b"]
    g, p, n = est.design(a)
    co = est.weights(g, p, n)
    res = est.estimate(a, b)
    d, t = row["effective"], row["terrain"]
    info = {k: row.get(k) for k in ("key", "group", "law", "wave", "phase", "theta", "mode", "C", "V")}
    info.update(d_m=d[16], z_disparity_m=t[16], min_m=min(d), max_m=max(d),
                n_plus=len(p), n_minus=len(n), g_max=max(abs(g)), **res["methods"])
    for name in LINEAR:
        w = co.get(name)
        info[name+"_L1"] = res["gain"].get(name)
        info[name+"_leak"] = res["leakage"].get(name)
        info[name+"_ideal"] = None if w is None else w @ (d*g)
        if w is not None and algebra is not None:
            fixed = .075*g
            tests = dict(truth=abs(w@fixed-.075), parallel=abs(w@(fixed+.15*g)-.225),
                         predicted=abs(w@(fixed+.01)-(.075+.01*w.sum())))
            if name in ("balance", "pairs", "constant", "affine", "affine_flow"):
                tests["offset"] = abs(w@(fixed+.01)-.075)
            if name in ("affine", "affine_flow"):
                tests["line"] = abs(w@(fixed+.005+.002*est.X)-.075)
            if name == "affine_flow":
                tests["ramp"] = abs(w@(fixed+.005+.002*est.X+.012*est.X*g)-.075)
            for kind, err in tests.items():
                algebra.append((row["key"], name, kind, err))
    info["offset_error"] = None if "polar" not in co else .010*co["polar"].sum()
    both = min(len(p), len(n)) >= 2
    info["ideal_gap"] = abs(info["plus_ideal"]-info["minus_ideal"]) if both else None
    info["observed_gap"] = abs(info["plus"]-info["minus"]) if both else None
    if "transport" in row:
        trans = est.estimate(a, row["transport"])["methods"]
        info.update({k+"_transport": trans[k] for k in est.METHODS})
    else:
        info.update({k+"_transport": None for k in est.METHODS})
    for k, regime, pad in (("C", "C", 0.), ("V", "V", 0.), ("CP", "C", .15), ("VP", "V", .15)):
        cert = est.outer(a, b, regime=regime, pointing_m=pad)
        truth = d[16] if pad == 0 else t[16]
        covers = included(cert, truth)
        info.update({k+"_status": cert["status"], k+"_covers": covers,
                     k+"_union": json.dumps(cert["intervals_m"], separators=(",", ":"))})
        if row[regime]:
            need(covers, (row["key"], k, cert, truth))
    return info


def test_equal(rows, source):
    checks = []
    for theta in (*THETA, "gaussian"):
        triplet = [next(row for row in source if row.get("theta") == theta and row.get("mode") == key)
                   for key in ("level", "point", "pre_mimic")]
        spread = max(float(np.ptp(np.stack([r[k] for r in triplet]), axis=0).max()) for k in ("a", "b"))
        need(spread < 1.e-12, "ray-equivalent worlds")
        tests = [rows[source.index(r)] for r in triplet]
        checks.append(dict(theta=theta, log_gap=spread,
                           polar=[r["polar"] for r in tests], C=[r["C_status"] for r in tests],
                           VP=[r["VP_status"] for r in tests]))
    blank = rows[-1]
    need(blank["key"] == "blank" and all(blank[k] is None for k in est.METHODS)
         and blank["C_status"] == "abstain", "blank")
    return checks


def aggregate(group, batch):
    out = dict(group=group, n=len(batch))
    valid = [r for r in batch if r["polar"] is not None]
    out.update(both=len(valid), true_group_diff=sum(r["ideal_gap"] > .01 for r in valid),
               offset_residual=sum(abs(r["offset_error"]) > .001 for r in valid))
    for plus, minus, stem in [("plus", "minus", ""), ("ssd_plus", "ssd_minus", "ssd_")]:
        same = [r for r in valid if r[plus]*r[minus] > 0]
        out[stem+"same"] = len(same)
        out[stem+"opposite"] = sum(r[plus]*r[minus] < 0 for r in valid)
        out[stem+"close_false"] = sum(abs(r[plus]-r[minus]) <= .01 and
                                      abs((r[plus]+r[minus])/2-r["z_disparity_m"]) > .01 for r in same)
    for k in ("C", "V", "CP", "VP"):
        out[k+"_valid_model"] = sum(r[k[0]] for r in batch)
        out[k+"_signs"] = sum(r[k+"_status"] in SIGNED for r in batch)
        out[k+"_conflict"] = sum(r[k+"_status"] == "conflict" for r in batch)
        out[k+"_miss"] = sum(not r[k+"_covers"] for r in batch)
    stats = []
    for name in est.METHODS:
        record = dict(group=group, method=name, n=len(batch))
        for target, key, suffix in (("z_disparity_m", name, ""), ("d_m", name, "_eff"),
                                    ("d_m", name+"_ideal", "_ideal"),
                                    ("d_m", name+"_transport", "_transport")):
            pairs = [(r["key"], abs(r[key]-r[target])) for r in batch if r.get(key) is not None]
            worst = max(pairs, key=lambda t:t[1]) if pairs else (None, None)
            record["est"+suffix] = len(pairs)
            record["mae"+suffix] = np.mean([p[1] for p in pairs]) if pairs else None
            record["max"+suffix] = worst[1]
            record["worst"+suffix] = worst[0]
        stats.append(record)
    return out, stats


def summarize(rows):
    primary = [r for r in rows if r["group"] != "extra"]
    need(len(primary) == 156 and len(rows) == 162, "denominator")
    stats, groups = [], []
    for group in ("uniform", "texture", "flat", "drift", "control", "extra"):
        subset = [r for r in rows if r["group"] == group]
        batches = [(group, subset)]
        if group in ("uniform", "texture"):
            batches.extend((group+"_"+law, [r for r in subset if r["law"] == law]) for law in ("Lambert", "LS"))
        if group in ("flat", "drift"):
            batches.extend((mode, [r for r in subset if r["mode"] == mode])
                           for mode in dict.fromkeys(r["mode"] for r in subset))
        for key, selected in batches:
            out, sub = aggregate(key, selected)
            stats.extend(sub)
            groups.append(out)
    return groups, stats


def run():
    a, b = list(cases(5)), list(cases(9))
    need([r["key"] for r in a] == [r["key"] for r in b] and
         len(set(r["key"] for r in a)) == len(a), "pairing")
    tests = []
    rows = [inspect(r, tests) for r in a]
    others = [inspect(r, None) for r in b]
    changed, gaps = [], []
    for r, s in zip(rows, others):
        for k in (*est.METHODS, "C_status", "V_status", "CP_status", "VP_status", "n_plus", "n_minus"):
            if k not in est.METHODS or r[k] is None or s[k] is None:
                if r[k] != s[k]:
                    changed.append((r["key"], k, r[k], s[k]))
            else:
                gaps.append((r["key"], k, abs(r[k]-s[k])))
    meta = dict(D=D, n=len(rows), max_ray_residual_m=max(r["root"] for r in a+b),
                quadrature_log_max=max(np.max(abs(p[k]-q[k])) for p,q in zip(a,b)
                                       for k in ("a", "b")),
                quadrature_estimate_max=max(gaps, key=lambda t:t[2]),
                quadrature_large_differences=[r for r in gaps if r[2] > 1.e-9],
                quadrature_category_changes=changed,
                algebra_count=len(tests), algebra_max=max(tests, key=lambda t:t[3]),
                algebra_failures=[t for t in tests if t[3] > 1e-9],
                equivalent=test_equal(rows, a))
    groups, stats = summarize(rows)
    return {"cases.csv": rows, "groups.csv": groups, "errors.csv": stats, "checks.json": meta}


def csv_text(rows):
    s = io.StringIO()
    f = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    f.writeheader()
    for row in rows:
        f.writerow({k:format(v, ".12g") if isinstance(v, float) else v for k,v in row.items()})
    return s.getvalue()


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--record"]), "study.py [--record]")
    start = perf_counter()
    tables = run()
    print("computation_s", perf_counter()-start, "peak_MiB",
          getattr(psutil.Process().memory_info(), "peak_wset", 0)/2**20)
    for name, obj in tables.items():
        text = csv_text(obj) if name.endswith("csv") else json.dumps(obj, allow_nan=False, indent=2)+"\n"
        path = HERE/name
        if sys.argv[1:]:
            with path.open("x", encoding="ascii", newline="\n") as fp:
                fp.write(text)
        else:
            need(path.read_text(encoding="ascii")==text, name)
        print(name, len(text))
