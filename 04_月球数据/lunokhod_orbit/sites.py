"""Check every frozen RR station against both native scanlines. No data products."""
import argparse
import csv
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lunokhod_orbit.runtime import (HERE, PLAN, R, ROOT, build, check, esu, jacobian, np, pair,
                                     project, world)
from lunokhod_orbit.audit import publish
from lalt_orbit.tracks import windows

CFG = PLAN["sites"]


def read_centers(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [{k: row[k] for k in ("site", "orbit", "utc_first", "utc_last", "lon_e_deg", "lat_n_deg")}
                for row in csv.DictReader(f)]
    check(len({r["site"] for r in rows}) == len(rows) and len({r["orbit"] for r in rows}) == 8,
          "site handoff")
    keys = "\n".join("|".join(row.values()) for row in rows).encode("ascii")
    check(len(rows) == 219 and hashlib.sha256(keys).hexdigest() ==
          "7f2fb2633b4a5c25b0a7abcb6d81459f965e27e90f9d2d0069abb96ea2a29724", "E008 source changed")
    return rows


def geometry(shared):
    path = (shared or ROOT)/"05_算法代码/wide_stereo/geometry.py"
    check(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() ==
          "daf62ba87983e95623e6e32711411f96439f871494599a84ada3dd2d03096963", "wide projection changed")
    spec = importlib.util.spec_from_file_location("_e008_wide", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def endpoints(point):
    """Sphere exponential map, using coordinates east and south, all four combinations."""
    a = CFG["corner_half_m"]
    basis = esu(point)
    w = a*math.sqrt(2)/R
    return np.array([point] + [math.cos(w)*point + R*math.sin(w)/math.sqrt(2)*basis[:, :2]@[e, s]
                              for e in (-1., 1.) for s in (-1., 1.)])


def clearance(c, u, v):
    return np.minimum.reduce([u-c.span[0]+.5, c.span[1]-.5-u, v+.5, c.nl-.5-v])


def exact_margin(cams, lon, lat, height):
    d = project(cams, lon, lat, height)
    if not all(r["inside"] for r in d.values()):
        return -1.
    return min(float(clearance(cams[k], r["sample"], r["line"])) for k, r in d.items())


def site_checks(module, cams, item):
    lon, lat = float(item["lon_e_deg"]), float(item["lat_n_deg"])
    point = world(lon, lat)
    positions = endpoints(point)
    rays = (positions/R @ esu(point)).T[:, :, None]
    low, high, step = CFG["height_grid_m"]
    h = np.arange(low, high+step, step, dtype=float)
    zero = len(h)//2
    buf = dict(item)
    views = build(module, cams, lon, lat)
    margins = []
    max_err, max_line = 0., 0.
    direct = project(cams, lon, lat, 0)
    visible = all(x["inside"] for x in direct.values())
    if visible:
        obs = [cams[p].ray(r["sample"], r["line"]) for p, r in direct.items()]
        _, gap, angle = cams.model.triangulate(*obs)
        jac = np.vstack([jacobian(c, point, CFG["gradient_step_m"]) for c in cams.values()])
        buf.update(angle_deg=angle, closure_gap_m=gap, condition=float(np.linalg.cond(jac)),
                   z_noise_m_per_px=float(np.linalg.norm(np.linalg.pinv(jac)[2])))
    for i, v in enumerate(views, 1):
        c = v.cam
        s, l = v.project(rays, h, diagnostics=True)
        check(np.isfinite(s).all() and np.isfinite(l).all(), "need larger scan interval "+item["site"])
        a, b = v.project(rays, h)
        margin = clearance(c, s, l)
        margins.append(margin)
        check(np.array_equal(np.isfinite(a) & np.isfinite(b), margin > 0), "science mask")
        for j, pos in enumerate(positions):
            for k in (0, zero, -1):
                q = pos*(1+h[k]/R)
                xy = c.project(q)
                max_err = max(max_err, math.dist((s[j, k], l[j, k]), xy))
                check(c.inside(*xy) == (margin[j, k] > 0), "support disagreement")
        z0 = direct[c.pid]
        buf[f"s{i}"] = z0["sample"]
        buf[f"l{i}"] = z0["line"]
        buf[f"ok{i}"] = int(z0["inside"])
        buf[f"line_min{i}"] = float(l.min())
        buf[f"line_max{i}"] = float(l.max())
        max_line = max(max_line, float(np.max(np.abs(l-z0["line"]))))
    check(max_err <= .01, "line-plane approximation")
    full = np.min(margins, axis=(0, 1))
    buf.update(zero_visible=int(visible), max_line_departure_px=max_line, check_max_px=max_err,
               zero_center_margin_px=float(np.min(margins, axis=0)[0, zero]),
               zero_box_margin_px=float(full[zero]))
    f = lru_cache(maxsize=None)(lambda z: exact_margin(cams, lon, lat, z))
    sampled = np.array([f(z) for z in h])
    for m in CFG["windows_px"]:
        def feasible(z):
            return f(z) >= m if m == 0 else f(z) > m
        valid = sampled >= m if m == 0 else sampled > m
        check(np.array_equal(valid, np.min(margins, axis=0)[0] > m), "direct versus interpolated")
        intervals, count = windows(h.tolist(), feasible, CFG["refine_m"])
        coarse, _ = windows(h[::2].tolist(), feasible, CFG["refine_m"])
        same = (len(intervals) == len(coarse)
                and all(abs(x-y) <= CFG["refine_m"] for a, b in zip(intervals, coarse) for x, y in zip(a, b)))
        buf[f"windows_{m}_m"] = json.dumps(intervals, separators=(",", ":"))
        buf[f"stable_{m}"] = int(same)
        buf[f"center_n_{m}"] = count
        buf[f"box_n_{m}"] = int((full > m).sum())
        buf[f"box_zero_{m}"] = int(full[zero] > m)
    return buf


def report(rows):
    group = {}
    for orbit in ("all", *sorted({r["orbit"] for r in rows}, key=int)):
        sub = [r for r in rows if orbit == "all" or r["orbit"] == orbit]
        out = dict(total=len(sub), zero=sum(r["zero_visible"] for r in sub))
        for key in ("angle_deg", "z_noise_m_per_px", "condition", "check_max_px",
                    "max_line_departure_px", "zero_center_margin_px", "zero_box_margin_px"):
            a = [r[key] for r in sub if key in r]
            out[key+"_min_median_max"] = np.percentile(a, [0, 50, 100]).tolist() if a else None
        for m in CFG["windows_px"]:
            out[f"center_zero_{m}"] = sum(r["zero_center_margin_px"] > m for r in sub)
            for field in ("stable_", "box_zero_"):
                out[field+str(m)] = sum(r[field+str(m)] for r in sub)
            for mode in ("center", "box"):
                v = [r[f"{mode}_n_{m}"] for r in sub]
                out[f"{mode}_any_{m}"] = sum(c > 0 for c in v)
                out[f"{mode}_all_{m}"] = sum(c == 89 for c in v)
        group[orbit] = out
    return group


def main(shared, source, verify):
    centers = read_centers(source)
    module = geometry(shared)
    rows = []
    with pair(shared) as cams:
        for i, item in enumerate(centers):
            rows.append(site_checks(module, cams, item))
            if (i+1) % 20 == 0:
                print(i+1, item["site"], flush=True)
    stats = report(rows)
    publish("station_windows.csv", rows, verify)
    publish("station_summary.json", stats, verify)
    print(stats["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shared", type=Path)
    p.add_argument("--centers", type=Path, default=HERE/"station_windows.csv")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    main(args.shared, args.centers, args.verify)
