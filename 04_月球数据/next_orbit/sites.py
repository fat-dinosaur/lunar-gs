"""Fixed-order E014 geometry only. No image, sensor measurements or predictions."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math

import numpy as np
from threadpoolctl import threadpool_info

from gate import locked
from reference import CACHE, HERE, PLAN, PIDS, R, check
from runtime import build, esu, jacobian, pair, project, world
from inputs import table
from reiner_orbit.support import windows

CFG = PLAN["sites"]
LEVELS = list(range(-11000, 11001, 250))
GUARDS = CFG["windows_px"]


def endpoints(p):
    half = CFG["corner_half_m"]
    e, s = esu(p).T[:2]
    angle = math.sqrt(2)*half/R
    return np.array([p]+[math.cos(angle)*p+R*math.sin(angle)*(i*e+j*s)/math.sqrt(2)
                         for i in (-1, 1) for j in (-1, 1)])


def clearance(c, u, v):
    return np.minimum.reduce([u-c.span[0]+.5, c.span[1]-.5-u, v+.5, c.nl-.5-v])


def check_site(cams, site):
    lon, lat = float(site["lon_e_deg"]), float(site["lat_n_deg"])
    point = world(lon, lat)
    positions = endpoints(point)
    ray = (positions/R @ esu(point)).T[:, :, None]
    levels = np.asarray(LEVELS)
    row = dict(site)
    row.update(angle_deg=None, closure_gap_m=None, closure_m=None, condition=None, z_noise_m_per_px=None)

    @lru_cache(maxsize=None)
    def direct(h):
        return project(cams, lon, lat, h)

    def allowed(h, m):
        for pid, d in direct(h).items():
            if not d["inside"] or (m and clearance(cams[pid], d["sample"], d["line"]) <= m):
                return False
        return True

    row["zero_visible"] = int(allowed(0, 0))
    if row["zero_visible"]:
        obs = [cams[pid].ray(d["sample"], d["line"]) for pid, d in direct(0).items()]
        recovered, gap, angle = cams.model.triangulate(*obs)
        A = np.vstack([jacobian(c, point, CFG["gradient_step_m"]) for c in cams.values()])
        closure = math.dist(recovered, point)
        check(closure <= PLAN["checks"]["max_synthetic_closure_m"], "seed closure "+site["site"])
        row.update(angle_deg=angle, closure_gap_m=gap, closure_m=closure,
                   condition=float(np.linalg.cond(A)), z_noise_m_per_px=float(np.linalg.norm(np.linalg.pinv(A)[2])))
    for m in GUARDS:
        feasible = lambda z: allowed(z, m)
        flags = [feasible(h) for h in LEVELS]
        runs = windows(LEVELS, feasible, CFG["refine_m"])
        coarse = windows(LEVELS[::2], feasible, CFG["refine_m"])
        stable = len(runs) == len(coarse) and all(
            abs(u-v) <= CFG["refine_m"] for a, b in zip(runs, coarse) for u, v in zip(a, b))
        row[f"windows_{m}_m"] = json.dumps(runs, separators=(",", ":"))
        row[f"stable_{m}"] = int(stable)
        row[f"center_n_{m}"] = sum(flags)
        row[f"center_zero_{m}"] = int(feasible(0))
        row[f"center_mask_{m}"] = "".join("1" if x else "0" for x in flags)

    for j, pid in enumerate(PIDS, 1):
        d = direct(0)[pid]
        row.update({f"s{j}": d["sample"], f"l{j}": d["line"], f"ok{j}": int(d["inside"]),
                    f"line_min{j}": None, f"line_max{j}": None, f"reason{j}": d["reason"]})
    row.update(check_max_px=None, max_line_departure_px=None, zero_center_margin_px=None,
               zero_box_margin_px=None, interpolated="no_center_root")
    for m in GUARDS:
        row.update({f"box_n_{m}": None, f"box_zero_{m}": None, f"box_mask_{m}": None})
    if any(d["line"] is None for d in direct(0).values()):
        return row

    grids = build(None, cams, lon, lat, half=CFG["seed_line_half_px"])
    margins, support, err, dl = [], [], [], []
    for j, view in enumerate(grids, 1):
        c = view.cam
        s, l = view.project(ray, levels, diagnostics=True)
        if not np.isfinite(s+l).all():
            row["interpolated"] = "seed_line_interval_incomplete"
            return row
        u, v = view.project(ray, levels)
        mask = np.isfinite(u) & np.isfinite(v)
        margin = clearance(c, s, l)
        check(np.array_equal(mask, (s >= c.span[0]-.5) & (s < c.span[1]-.5)
                             & (l >= -.5) & (l < c.nl-.5)), "interpolated mask")
        for k, pos in enumerate(positions):
            for h in CFG["cross_check_m"]:
                idx = LEVELS.index(h)
                xy = c.project(pos*(1+h/R))
                err.append(math.dist((s[k, idx], l[k, idx]), xy))
                check(c.inside(*xy) == mask[k, idx], "sample mask "+site["site"])
        row[f"line_min{j}"], row[f"line_max{j}"] = float(l.min()), float(l.max())
        dl.append(float(np.max(abs(l-direct(0)[c.pid]["line"]))))
        margins.append(margin)
        support.append(mask)
    check(max(err) < PLAN["checks"]["max_interpolation_px"], "projection mismatch "+site["site"])
    both = np.logical_and.reduce(support)
    common = np.minimum.reduce(margins)
    zero = LEVELS.index(0)
    row.update(check_max_px=max(err), max_line_departure_px=max(dl), interpolated="checked",
               zero_center_margin_px=float(common[0, zero]),
               zero_box_margin_px=float(common[:, zero].min()))
    for m in GUARDS:
        valid = both if m == 0 else both & (common > m)
        check(np.array_equal(valid[0], [allowed(z, m) for z in LEVELS]), "height mask "+site["site"])
        box = valid.all(axis=0)
        row[f"box_n_{m}"] = int(box.sum())
        row[f"box_zero_{m}"] = int(box[zero])
        row[f"box_mask_{m}"] = "".join("1" if x else "0" for x in box)
    return row


def summary(rows):
    group = {}
    for track in ("all", *sorted({r["orbit"] for r in rows}, key=int)):
        a = [r for r in rows if track == "all" or track == r["orbit"]]
        agg = dict(total=len(a), seed=sum(r["zero_visible"] for r in a),
                   interpolation=dict(Counter(r["interpolated"] for r in a)))
        for k in ("angle_deg", "condition", "z_noise_m_per_px", "closure_m", "check_max_px",
                  "max_line_departure_px", "zero_center_margin_px", "zero_box_margin_px"):
            values = [r[k] for r in a if r[k] is not None]
            agg[k+"_min_median_max"] = np.percentile(values, [0, 50, 100]).tolist() if values else None
        for m in GUARDS:
            agg[f"stable_{m}"] = sum(r[f"stable_{m}"] for r in a)
            for mode in ("center", "box"):
                ns = [r[f"{mode}_n_{m}"] for r in a if r[f"{mode}_n_{m}"] is not None]
                agg[f"{mode}_zero_{m}"] = sum(r[f"{mode}_zero_{m}"] or 0 for r in a)
                agg[f"{mode}_any_{m}"] = sum(n > 0 for n in ns)
                agg[f"{mode}_all_{m}"] = sum(n == len(LEVELS) for n in ns)
                agg[f"{mode}_nodes_{m}"] = sum(ns)
                agg[f"{mode}_unknown_{m}"] = len(a)-len(ns)
        group[track] = agg
    return group


def publish(outputs, verify):
    for name, text in outputs.items():
        if verify:
            check((HERE/name).read_text(encoding="utf8") == text, "different "+name)
        else:
            (CACHE/name).write_text(text, encoding="utf8", newline="\n")
        print(name, "verified" if verify else "generated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    check(all(x["num_threads"] == 1 for x in threadpool_info()), "CPU single thread required")
    stations, _ = locked()
    rows = []
    with pair() as cams:
        for n, station in enumerate(stations, 1):
            rows.append(check_site(cams, station))
            if n % 40 == 0:
                print(n, flush=True)
    stats = summary(rows)
    print(stats["all"])
    publish({"station_windows.csv": table(rows),
             "station_summary.json": json.dumps(stats, indent=2, allow_nan=False)+"\n"}, args.verify)
