"""第一阶段。仅调用本目录模块，不读主评分代码和结果。"""
import argparse
from pathlib import Path

import numpy as np

from chain import IDS, METHODS, VERSIONS, inputs, publish, read_version, require, trail
from kernels import clearance, convergence, measure, supported
from support import CENTER, masks


def separated(a, b, dz, db):
    return abs(a["height_m"]-b["height_m"]) > dz or abs(a["bias_px"]-b["bias_px"]) > db


def verify_mode(record):
    coarse, refined = record["coarse"], record["refined"]
    for seq in (coarse, refined):
        require(all(x["score"] >= y["score"] for x, y in zip(seq, seq[1:])), "peak order")
    if not refined:
        require(record["status"] in ("no_overlap", "no_refinement"), "no peak")
        return False
    q = refined[0]
    edge = min(q["height_m"]-record["first_m"], record["last_m"]-q["height_m"])
    gap = q["score"]-(refined[1]["score"] if len(refined) > 1 else -1)
    require(edge == record["edge_m"] and gap == record["gap"], "peak metadata")
    flags = [(edge < 64, "height_limit"), (abs(q["bias_px"]) >= 35, "line_limit"),
             (q["score"] < .38, "weak"), (gap < .075, "ambiguous")]
    status = next((s for bad, s in flags if bad), "ok")
    require(status == record["status"], "rank decision")
    return status == "ok" and len(refined) >= 2


def veto_gap(q, rivals):
    scores = [x["score"] for x in rivals if x and separated(q, x, 20, 3)]
    return q["score"]-max(scores) if scores else None


def classify(accepted, dz, db, count, nominal):
    use = accepted and abs(dz) <= 20 and abs(db) <= 1 and count*5 >= 9409*4 and nominal
    unsafe = accepted and (abs(dz) > 40 or abs(db) > 4)
    return bool(use), bool(unsafe)


def location(v, key, case, r, fixed, common):
    b, p = (r["modes"][m] for m in ("balanced", "intensity"))
    ok, photo = verify_mode(b), verify_mode(p)
    chosen = b["refined"][0] if ok else None
    if ok and photo and separated(chosen, p["refined"][0], 40, 4):
        ok = False
    gap = None
    if v == "guarded" and ok:
        rivals = r["raw_challengers"]
        require(len(rivals) == len(r["refined_challengers"]) <= 5 and
                all(separated(chosen, x, 20, 3) for x in rivals) and
                all(x["score"] >= y["score"] for x, y in zip(rivals, rivals[1:])), "challengers")
        gap = veto_gap(chosen, r["refined_challengers"])
        require(gap == r["competitor_gap"], "veto gap")
        ok = gap is not None and gap >= .075
    require((chosen if ok else None) == r["chosen"], "selection")
    require((r["status"] == "ok") == (ok and common is not None), "final status")
    sparse = r["sparse"]
    if ok and sparse["status"] == "ok":
        conflict = separated(chosen, sparse, 30, 1.5)
        require(sparse["comparison"] == ("conflict" if conflict else "consistent"), "sparse check")
    n = int(common.sum()) if common is not None else 0
    d = clearance(common) if common is not None else 0.
    row = dict(version=v, case=key, truth_m=case["base_m"], truth_px=case["bias_px"],
               status=r["status"], competitor_gap=gap, sparse_status=sparse["status"],
               sparse_support=sparse.get("support"), sparse_comparison=sparse.get("comparison"),
               fixed=int(fixed.sum()) if fixed is not None else 0, common=n,
               fraction=n/9409, clearance_m=d, nominal40=supported(d, 40), guard40=supported(d, 40, 50))
    for label, mode in (("balanced", b), ("intensity", p)):
        row[label+"_status"] = mode["status"]
        row[label+"_gap"] = mode.get("gap")
        row[label+"_edge_m"] = mode.get("edge_m")
        row[label+"_peaks"] = len(mode["refined"])
    for label, peak in [("chosen", r["chosen"]), ("balanced", next(iter(b["refined"]), None)),
                        ("intensity", next(iter(p["refined"]), None)), ("sparse", sparse)]:
        for field, truth, unit in [("height_m", case["base_m"], "m"), ("bias_px", case["bias_px"], "px")]:
            value = (peak or {}).get(field)
            row[label+"_"+field] = value
            row[label+"_err_"+unit] = None if value is None else value-truth
        row[label+"_score"] = (peak or {}).get("score")
    row["usable"], row["unsafe"] = classify(ok, row["chosen_err_m"], row["chosen_err_px"], n,
                                             row["nominal40"])
    return row


def errors(err, mask):
    x = err[mask]
    require(np.isfinite(x).all() and x.size, "invalid error sample")
    return dict(n=x.size, fraction=x.size/9409, bias_m=x.mean(), mae_m=abs(x).mean(),
                rmse_m=np.sqrt(x@x/x.size), p95_m=np.quantile(abs(x), .95), max_m=abs(x).max(),
                center_m=err[CENTER] if mask[CENTER] else None)


def cross_version(key, a, b):
    same = np.isfinite(b["stereo"]) & np.isfinite(a["stereo"])
    require(np.array_equal(a["peak"], b["peak"]) and np.array_equal(a["raw"], b["raw"], equal_nan=True)
            and (b["gap"] <= a["gap"]).all(), "dense consistency")
    row = dict(case=key, gap_reduced=int((b["gap"] < a["gap"]).sum()),
               new_gap_rejections=int(((b["gap"] < .025) & (a["gap"] >= .025)).sum()),
               lost_stereo=int((np.isfinite(a["stereo"]) & ~same).sum()),
               fixed_xor=int((a["fixed"] ^ b["fixed"]).sum()),
               common_xor=int((a["common"] ^ b["common"]).sum()))
    for method in METHODS:
        row[method+"_max_delta_m"] = float(abs(a[method][same]-b[method][same]).max())
    return row


def run(root):
    base = root/"local/external/E007"
    cfg, cases, files, report = trail()
    items = [inputs(base, key, cfg, c, f) for key, c, f in zip(IDS, cases, files, strict=True)]
    report["delivery"] = [i[2] for i in items]
    arrays, loc, checks, metrics, taps, changes = [], [], [], [], [], []
    versions = {v: read_version(base, v, [i[1] for i in items], report, arrays) for v in VERSIONS}
    for key, case, (truth, _, _) in zip(IDS, cases, items):
        accepted = {}
        for v in VERSIONS:
            r, a = versions[v][key]
            fixed, common = masks(v, key, r, a, checks) if a else (None, None)
            loc.append(location(v, key, case, r, fixed, common))
            if a:
                accepted[v] = a
        both = None
        if len(accepted) == 2:
            left, right = accepted.values()
            changes.append(cross_version(key, left, right))
            both = left["common"] & right["common"]
        for v, a in accepted.items():
            distance = clearance(a["common"])
            for m in METHODS:
                tag = dict(version=v, case=key, method=m)
                err = a[m]-truth
                for label, mask in [("finite", np.isfinite(a[m])), ("fixed", a["fixed"]),
                                    ("common", a["common"]), ("intersection", both)]:
                    if mask is not None and mask.any():
                        metrics.append(dict(**tag, domain=label, **errors(err, mask)))
                for label, z in [("prediction", a[m]), ("error", err), ("truth", truth)]:
                    taps.append(dict(**tag, field=label, clearance_m=distance, **measure(z, distance)))
    passed = []
    for v in VERSIONS:
        rows = [r for r in loc if r["version"] == v]
        count = sum(r["usable"] for r in rows)
        unsafe = sum(r["unsafe"] for r in rows)
        report[v] = dict(usable=count, unsafe=unsafe, denominator=len(rows),
                         arrays=sum(r["version"] == v for r in arrays))
        passed.append(count >= 2 and unsafe == 0 and len(rows) == 3)
    report["synthetic_gate"] = all(passed)
    return {"evidence.json": report, "arrays.csv": arrays, "decisions.csv": loc,
            "diagnostics.csv": checks, "errors.csv": metrics, "footprints.csv": taps,
            "changes.csv": changes, "quadrature.csv": convergence()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="主仓根目录，仅读固定人工交接路径")
    p.add_argument("--write", action="store_true", help="仅首次创建，已有文件只读核对")
    args = p.parse_args()
    outputs = run(args.root)
    print(outputs["evidence.json"]["synthetic_gate"])
    publish(outputs, args.write)
