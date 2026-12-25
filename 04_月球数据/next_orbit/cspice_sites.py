"""E014 supplemental comparison. Preserve the original runtime and direct outputs."""
import argparse
import csv
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
import spiceypy as sp
from threadpoolctl import threadpool_info

from gate import locked
from inputs import table
from reference import HERE, PIDS, PLAN, R, check, git
from runtime import build, esu, pair, world
from sites import CFG, LEVELS, check_site, clearance, endpoints, publish, summary

BASE = "2e15aaf328f8d3049cbfe4b160bfbb9c82451fb7"
FROZEN = ("runtime.py direct.py audit.py inputs.py gate.py reference.py sites.py plan.json "
          "inputs.csv lock.json geometry.json geometry_samples.csv station_windows.csv station_summary.json")
LIMIT = PLAN["checks"]


def environment():
    folder = Path(__file__).resolve().parent
    check(Path(sp.__file__).resolve().parent ==
          Path(r"E:\毕业设计\lunar-gs\local\pkg\Lib\site-packages\spiceypy"), "unapproved SPICE module")
    check(all(t["num_threads"] == 1 for t in threadpool_info()), "need single CPU thread")
    for file in FROZEN.split():
        original = git("cat-file", "blob", BASE+":04_月球数据/next_orbit/"+file)
        check((folder/file).read_bytes().replace(b"\r\n", b"\n") == original, "modified "+file)
    return dict(source_commit=BASE, spiceypy=sp.__version__, toolkit=sp.tkvrsn("TOOLKIT"))


def tabulate(cam):
    """Memoize exact line centres without changing the solver for fractional lines."""
    original = cam.pose
    n = cam.nl
    p, a = np.empty((n, 3)), np.empty((n, 3, 3))
    t = np.empty(n)
    for i in range(n):
        t[i] = cam.et(i)
        p[i], a[i] = original(i)
    if hasattr(original, "cache_clear"):
        original.cache_clear()

    @lru_cache(maxsize=4096)
    def cached(line):
        i = int(line)
        if 0 <= i < n and line == i:
            return p[i], a[i]
        return original(line)

    cam.pose = cached
    return t, p, a


def describe(x):
    x = np.asarray(x, dtype=float)
    check(np.isfinite(x).all() and x.size, "invalid difference array")
    return dict(n=x.size, mean=float(x.mean()), rms=float(np.mean(x*x)**.5),
                min=float(x.min()), max=float(x.max()), max_abs=float(abs(x).max()))


def scan(csp, direct):
    t, p, a = tabulate(csp)
    u, q, b = tabulate(direct)
    delta = np.linalg.norm(p-q, axis=-1)
    ab = a.transpose(0, 2, 1)@b
    sine = np.linalg.norm(ab-ab.transpose(0, 2, 1), axis=(1, 2))/(2*math.sqrt(2))
    angle = np.arctan2(sine, (np.trace(ab, axis1=1, axis2=2)-1.)/2)
    out = dict(clock_s=describe(t-u), origin_m=describe(delta), rotation_rad=describe(angle),
               max_entry=float(abs(a-b).max()), worst_origin_line=int(delta.argmax()),
               worst_rotation_line=int(angle.argmax()))
    print(csp.pid, "scan", out, flush=True)
    check(len(t) == 52224 and abs(t-u).max() < 1.e-6 and delta.max() <= LIMIT["max_sincpt_m"]
          and max(angle.max(), out["max_entry"]) <= LIMIT["max_attitude_diff"], "scan difference")
    return out


def side_by_side(cams, direct, s):
    """All diagnostics, including sample predictions outside the science columns."""
    lo, la = float(s["lon_e_deg"]), float(s["lat_n_deg"])
    p = world(lo, la)
    rays = (endpoints(p)/R@esu(p)).T[:, :, None]
    levels = np.array(LEVELS)
    views = [build(None, c, lo, la, half=CFG["seed_line_half_px"]) for c in (cams, direct)]
    result = {}
    for j, (a, b) in enumerate(zip(*views, strict=True), 1):
        check(a.cam.pid == b.cam.pid == PIDS[j-1], "view order")
        u, v = a.project(rays, levels, diagnostics=True)
        x, y = b.project(rays, levels, diagnostics=True)
        check(np.isfinite(u+v+x+y).all() and u.shape == (5, 89), "incomplete line solution")
        e = np.hypot(u-x, v-y)
        m1, m2 = clearance(a.cam, u, v), clearance(b.cam, x, y)
        valid1, valid2 = [np.isfinite(z.project(rays, levels)[0]) for z in (a, b)]
        check(np.array_equal(valid1, valid2) and np.array_equal(m1 > 64., m2 > 64.),
              "per-view masks "+s["site"])
        check(e.max() <= LIMIT["max_roundtrip_px"], "grid shift "+s["site"])
        result.update({f"max_grid_shift_{j}_px": float(e.max()), f"max_abs_du{j}_px": float(abs(u-x).max()),
                       f"max_abs_dv{j}_px": float(abs(v-y).max()),
                       f"nearest_guard_{j}_px": float(np.minimum(abs(m1), abs(m1-64)).min())})
    return result


def reconcile(row, ref):
    check(set(row) == set(ref), "columns")
    out = dict(site=row["site"], orbit=row["orbit"])
    for k, v in row.items():
        if k in ("windows_0_m", "windows_64_m"):
            a, b = np.array(json.loads(v)), np.array(json.loads(ref[k]))
            check(a.shape == b.shape == (1, 2), "interval count "+row["site"])
            out[k+"_start_diff"] = float(a[0, 0]-b[0, 0])
            out[k+"_end_diff"] = float(a[0, 1]-b[0, 1])
            check(abs(a-b).max() <= CFG["refine_m"], "range changed "+row["site"])
        elif isinstance(v, (int, str)):
            check(str(v) == ref[k], "status or mask changed "+row["site"]+" "+k)
        else:
            out[k+"_diff"] = float(v)-float(ref[k])
    for j in (1, 2):
        d = math.hypot(out[f"s{j}_diff"], out[f"l{j}_diff"])
        check(d <= LIMIT["max_roundtrip_px"], "seed shift "+row["site"])
        out[f"seed_shift_{j}_px"] = d
    return out


def main(verify):
    result = environment()
    sites, _ = locked()
    with (HERE/"station_windows.csv").open(encoding="utf8", newline="") as f:
        baseline = list(csv.DictReader(f))
    check(len(baseline) == len(sites) == 436, "wrong cohort")
    current, diffs = [], []
    with pair(engine="cspice") as cams, pair() as direct:
        result["scans"] = {p: scan(cams[p], direct[p]) for p in PIDS}
        for i, (site, ref) in enumerate(zip(sites, baseline, strict=True), 1):
            row = check_site(cams, site)
            d = reconcile(row, ref)
            d.update(side_by_side(cams, direct, site))
            current.append(row)
            diffs.append(d)
            if i % 40 == 0:
                print(i, site["site"], flush=True)
    check(sp.ktotal("ALL") == 0, "open pool")
    result["all"] = summary(current)["all"]
    result["deltas"] = {k: describe([r[k] for r in diffs]) for k in diffs[0] if k not in ("site", "orbit")}
    result.update(n_gridded_view_positions=436*2*5*89, n_discrete_mask_changes=0,
                  n_center_layers=436*89, n_per_view_mask_changes=0)
    publish({"cspice_sites.json": json.dumps(result, indent=2, allow_nan=False)+"\n",
             "cspice_deltas.csv": table(diffs)}, verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)
