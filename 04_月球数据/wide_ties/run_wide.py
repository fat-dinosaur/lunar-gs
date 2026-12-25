"""Reproduce frozen synthetic and/or GB-1 development cases in a single process."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import io
import json
import sys
import time

from wide_match import COLUMNS, cv, match_strips, np, single_cpu
from wide_rays import local_height, triangulate_matches
from synthetic import render, truth

HERE = Path(__file__).resolve().parent
DIGEST = "f8388b5fbf57502695bca286fc9a8e38018060f6b1c6073adf7fdb5b36ef4b09"
data = (HERE/"plan.json").read_bytes()
if hashlib.sha256(data).hexdigest() != DIGEST:
    raise RuntimeError("frozen plan changed")
PLAN = json.loads(data)


def table(records):
    f = io.StringIO()
    columns = list(dict.fromkeys(k for r in records for k in r))
    writer = csv.DictWriter(f, columns, lineterminator="\n")
    writer.writeheader()
    for r in records:
        writer.writerow({k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                         for k, v in r.items()})
    return f.getvalue().encode()


def query_grid(rows, cols):
    x, y = np.meshgrid(np.linspace(.05, .95, 19)*(cols-1), np.array([.25, .5, .75])*(rows-1))
    return np.stack([x.ravel(), y.ravel()], -1)


def run_pair(name, images, cams, origins, case=None, *, guard=False):
    rows, cols = images[0].shape
    match = match_strips(*images)
    ties = match["ties"]
    sol = triangulate_matches(match, *cams, origins, None if case else PLAN["gb"]["radius_m"])
    p = sol["points"]
    ids = p[:, 0].astype(int)
    rec = dict(case=name, rows=rows, cols=cols, image_status=match["status"],
               n_ties=len(ties), n_points=len(p))
    rec.update({k: v for k, v in match.items() if k not in ("ties", "status")})
    rec.update({k: v for k, v in sol.items() if k != "points"})
    if len(p):
        rec.update(median_dx_px=np.median(ties[ids, 2]-ties[ids, 0]),
                   span0_px=np.ptp(ties[ids, 0]), span1_px=np.ptp(ties[ids, 2]),
                   line_resid_p90_px=np.quantile(abs(p[:, 7]), .9),
                   height_p10_m=np.quantile(p[:, 4], .1), height_p90_m=np.quantile(p[:, 4], .9))
    grid = query_grid(rows, cols)
    queries = [dict(case=name, x0=q[0], y0=q[1], **local_height(match, sol, *q, guard=guard)) for q in grid]
    rec["local_ok"] = sum(q["status"] == "ok" for q in queries)
    rec["local_total"] = len(queries)
    truth_err = None
    if case:
        rec.update(illumination=case[5], injected_px=case[4])
        if name.startswith("N"):
            rec["pass"] = sol["status"] != "ok"
        else:
            rec["pass"] = False
            target, h = truth(case, cams, ties[:, :2])
            truth_err = np.linalg.norm(target-ties[:, 2:4], axis=1)
            if len(ties):
                rec["precision_before"] = np.mean(truth_err <= 2)
            if len(p):
                zerr = abs(p[:, 4]-h[ids])
                rec.update(precision_after=np.mean(truth_err[ids] <= 2),
                           line_error_px=abs(sol["delta_px"]-case[4]),
                           median_z_error_m=np.median(zerr), p90_z_error_m=np.quantile(zerr, .90),
                           median_transfer_px=np.median(truth_err[ids]),
                           p90_transfer_px=np.quantile(truth_err[ids], .90))
                rec["pass"] = bool(rec["precision_after"] >= .9 and rec["line_error_px"] <= 1.
                                   and rec["median_z_error_m"] <= 5.)
            _, hq = truth(case, cams, grid)
            for q, h0 in zip(queries, hq):
                if q["status"] == "ok":
                    q["error_m"] = abs(q["height_m"]-h0)
            errors = [q["error_m"] for q in queries if "error_m" in q]
            if errors:
                rec.update(local_med_error_m=np.median(errors), local_p90_error_m=np.quantile(errors, .9))
    point_map = {int(r[0]): r for r in p}
    candidates = []
    for i, tie in enumerate(ties):
        row = dict(case=name, index=i, **dict(zip(COLUMNS, tie)), accepted=int(i in point_map))
        if i in point_map:
            r = point_map[i]
            row.update(height_m=r[4], gap_m=r[5], angle_deg=r[6], residual_px=r[7], raw_gap_m=r[8])
        if truth_err is not None:
            row["transfer_error_px"] = truth_err[i]
        candidates.append(row)
    # Make all numerical tie fields auditable without retaining large dense arrays.
    rec["ties_sha256"] = hashlib.sha256(table(candidates)).hexdigest()
    return rec, queries, candidates


def synthetic_cases(guard=False):
    p = PLAN["synthetic"]
    for i, case in enumerate(p["cases"]):
        data, cams = render(case, p["seed"]+i)
        yield run_pair(case[0], data, cams, ((0, 0), (0, 0)), case, guard=guard)


def gb_cases(shared, guard=False):
    path = HERE.parent/"transfer_tiles"
    sys.path.insert(0, str(path))
    try:
        import gb_context as gb
    finally:
        sys.path.pop(0)
    if gb.HERE != path:
        raise RuntimeError("conflicting module")
    local = HERE.parents[1]/"local"
    cfg = PLAN["gb"]
    if tuple(cfg["pids"]) != gb.SECONDARY or cfg["solution"] != gb.PLAN["solution"]:
        raise RuntimeError("require 2010 GB-1 development pair")
    with gb.session(local, shared) as ctx:
        _, cameras, folder, *_ = ctx
        strips = [gb.raw_strip(folder, pid) for pid in cfg["pids"]]
        cams = [cameras[pid] for pid in cfg["pids"]]
        if [first for first, _ in strips] != cfg["strip_first"]:
            raise RuntimeError("unexpected development rows")
        x0, x1 = cfg["samples"]
        for i, start in enumerate(cfg["start_offsets"]):
            images, masks, origins = [], [], []
            for pid, (first, img) in zip(cfg["pids"], strips):
                stop = start+cfg["rows"]
                gb.allowed(pid, first+start, first+stop)
                block = img[start:stop, x0:x1]
                images.append(block)
                masks.append((block >= -32752) & (block <= 32767))
                origins.append((x0, first+start))
            rec, qs, candidates = run_pair("GB"+str(i+1), (*images, *masks), cams, origins, guard=guard)
            rec.update(x_origin=x0, first0=origins[0][1], first1=origins[1][1])
            yield rec, qs, candidates


def evaluate(group, shared):
    results, queries, examples = [], [], []
    cases = synthetic_cases() if group == "synthetic" else gb_cases(shared)
    start = time.perf_counter()
    for rec, qs, ties in cases:
        results.append(rec)
        queries.extend(qs)
        # Retain every failure in the summary and a spatially ordered tie sample.
        ordered = sorted(ties, key=lambda r: r["x0"])
        if ordered:
            examples.extend(ordered[j] for j in np.linspace(0, len(ties)-1, min(32, len(ties)), dtype=int))
        print(rec["case"], rec["status"], "ties/points", rec["n_ties"], rec["n_points"],
              "delta", rec.get("delta_px"), "local", rec["local_ok"], "pass", rec.get("pass"),
              "elapsed_s", round(time.perf_counter()-start, 2), flush=True)
    if len(queries) != 57*len(results):
        raise ValueError("incomplete query denominator")
    print("local query counts", Counter(q["status"] for q in queries))
    return {group+".csv": table(results), group+"_queries.csv": table(queries),
            group+"_sample.csv": table(examples)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("synthetic", "gb"))
    parser.add_argument("--shared", default="../../..")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with single_cpu():
        if cv.getNumThreads() != 1 or cv.ocl.useOpenCL():
            raise RuntimeError("CPU only")
        for name, content in evaluate(args.group, Path(args.shared).resolve()).items():
            if args.write:
                (HERE/name).write_bytes(content)
            if (HERE/name).read_bytes() != content:
                raise ValueError("differs from committed result "+name)
            print(name, hashlib.sha256(content).hexdigest())
