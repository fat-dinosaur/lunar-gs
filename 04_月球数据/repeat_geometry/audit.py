"""Run the registered optical geometry gate without imagery. No network calls."""
import argparse
import csv
import json
import math

import numpy as np
import scipy

from pinned import SOURCE, FRAME, HERE, R, require, save, pinned
from platforms import inventory
from runtime import MANIFEST, pair, sp, locate, world
from shells import grid, stats, save_csv, mask_at, N
from checks import camera_checks, identities


def angle(a, b):
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), a@b))


def unit(p):
    mag = np.linalg.norm(p)
    require(0. < mag < math.inf, "bad direction")
    return p/mag


def interval(x):
    return [float(min(x)), float(max(x))] if x else None


def inside(a, x, b):
    return a <= x <= b


def view(c, p, enu, row, prefix, issues):
    result = locate(c, p)
    fields = ("u", "v", "margin", "inc", "em", "phase", "sun_e", "sun_n", "sun_u")
    if result is None or not c.inside(*result[:2]):
        issues.append(prefix+"outside")
        row.update({prefix+k: None for k in fields})
        return None
    u, v, margin = result
    if margin < 64.:
        issues.append(prefix+"margin")
    ray = c.ray(u, v)
    sun = unit(1000.*sp.spkpos("SUN", c.et(v), FRAME, "NONE", "MOON")[0]-p)@enu
    obs = unit(ray.center-p)@enu
    require(obs[2] > 0, "far side")
    inc = angle(sun, np.array([0., 0., 1.]))
    em = angle(obs, np.array([0., 0., 1.]))
    side = SOURCE["images"][c.pid]["sun"]
    if not inside(30., inc, 75.):
        issues.append(prefix+"incidence")
    if not ((side == "e" and sun[0] > 0) or (side == "w" and sun[0] < 0)):
        issues.append(prefix+"solar_side")
    row.update({prefix+k: round(float(x), 9) for k, x in zip(
        fields, (u, v, margin, inc, em, angle(sun, obs), *sun), strict=True)})
    return ray, obs, sun


def stereo(cams, p, row, epoch, issues):
    up = unit(p)
    east = unit(np.array([-up[1], up[0], 0.]))
    enu = np.column_stack((east, np.cross(up, east), up))
    values = [view(c, p, enu, row, epoch+str(i)+"_", issues) for i, c in enumerate(cams.values(), 1)]
    keys = ("convergence", "solar_angle", "closure_m", "gap_m", "slope_e", "slope_n")
    if any(v is None for v in values):
        row.update({epoch+"_"+k: None for k in keys})
        return None
    (a, x, r), (b, y, s) = values
    conv = angle(x, y)
    diff = angle(r, s)
    if not inside(15., conv, 45.):
        issues.append(epoch+"_convergence")
    if diff > 5. or r[0]*s[0] <= 0:
        issues.append(epoch+"_solar")
    try:
        hit, gap, _ = cams.model.triangulate(a, b)
        closure = float(np.linalg.norm(hit-p))
        if not (closure <= .003 and gap <= .003):
            issues.append(epoch+"_closure")
    except ValueError:
        issues.append(epoch+"_rays")
        closure = gap = None
    slope = x[:2]/x[2]-y[:2]/y[2]
    row.update({epoch+"_"+k: round(float(z), 9) if z is not None else None
                for k, z in zip(keys, (conv, diff, closure, gap, *slope), strict=True)})
    return slope, (r, s)


def cross_epoch(a, b):
    result = dict(axis_deg=None, sun_cross_min=None, sun_cross_max=None)
    if a is not None and b is not None:
        x, y = a[0], b[0]
        if np.linalg.norm(x)*np.linalg.norm(y) > 0.:
            det = x[0]*y[1]-x[1]*y[0]
            result["axis_deg"] = round(math.degrees(math.atan2(abs(det), abs(x@y))), 9)
        angles = [angle(r, s) for r in a[1] for s in b[1]]
        result.update(sun_cross_min=round(min(angles), 9), sun_cross_max=round(max(angles), 9))
    return result


def shell_rows(site):
    data = pinned(HERE/"shells.csv",
                  "d0c39565f0d71289dfc0de5763b962bb5a73954d4174d0c40ed88bf20c60d3be")
    result = []
    for row in csv.DictReader(data.splitlines()):
        if row["site"] == site:
            for key, value in row.items():
                if key in ("grid", "site") or key.endswith("_hex"):
                    continue
                if key.endswith(("_margin_px", "_hit_m")):
                    row[key] = float(value) if value else None
                else:
                    row[key] = int(value)
            result.append(row)
    return result


def inspect(site):
    rows = [dict(site=site, k=k, east=int(e), north=int(n), lon=round(float(x), 10),
                 lat=round(float(y), 10)) for k, (e, n, x, y) in enumerate(grid(site))]
    points = world(*grid(site)[:, 2:].T)
    checks, results = {}, {}
    issues = [[] for _ in points]
    for epoch in "AB":
        with pair(site, epoch) as cameras:
            checks.update(camera_checks(cameras))
            results[epoch] = [stereo(cameras, p, row, epoch, err)
                              for p, row, err in zip(points, rows, issues, strict=True)]
    for i, row in enumerate(rows):
        row.update(cross_epoch(results["A"][i], results["B"][i]))
        row["failures"] = "|".join(issues[i])
    ids = identities(site, checks)
    shells = shell_rows(site)
    zero, = [r for r in shells if r["h_m"] == 0 and r["grid"] == "core"]
    for name in ("a1", "a2", "b1", "b2"):
        for mode in ("raw", "safe"):
            bits = sum(1 << i for i, row in enumerate(rows)
                       if name.upper()+"_outside" not in issues[i] and
                       (mode == "raw" or name.upper()+"_margin" not in issues[i]))
            require(bits == mask_at(zero, mode, (name,)), "nominal mask disagreement")
    columns = ("axis_deg", "sun_cross_min", "sun_cross_max")
    ranges = {key: interval([r[key] for r in rows if r[key] is not None])
              for key in rows[0] if key in columns or key[:1] in "AB"}
    failed = [r["k"] for r in rows if r["failures"]]
    ok = bool(len(rows) == N and not failed and not ids["failures"] and zero["safe_AB"] == N)
    obj = dict(nominal_ok=ok, failed_nodes=failed, identities=ids, cameras=checks,
               bounds=ranges, support=stats(shells))
    return obj, rows


def run(record):
    require(sp.__version__ == "8.4.0" and sp.tkvrsn("TOOLKIT") == "CSPICE_N0067", "SPICE version")
    require(inventory() == MANIFEST, "kernel inventory drift")
    report = dict(frame=FRAME, radius_m=R, spiceypy=sp.__version__, toolkit=sp.tkvrsn("TOOLKIT"),
                  numpy=np.__version__, scipy=scipy.__version__, sites={})
    rows = []
    for site in SOURCE["sites"]:
        obj, values = inspect(site)
        report["sites"][site] = obj
        rows.extend(values)
        print(site, "nominal_ok", obj["nominal_ok"], "rejected", len(obj["failed_nodes"]))
        print(json.dumps({k: v for k, v in obj["bounds"].items()
                          if k.endswith(("convergence", "_angle", "_m", "_deg", "_min", "_max"))}))
        print("failure kinds", sorted({r["failures"] for r in values if r["failures"]}))
    require(sp.ktotal("ALL") == 0, "SPICE leak")
    save_csv("nominal.csv", rows, record)
    path = HERE/"geometry.json"
    require(path.exists() or record, "missing offline report")
    save(path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    run(parser.parse_args().record)
