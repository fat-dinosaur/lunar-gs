"""Offline scalar-vs-table comparison. No timing in the deterministic record."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from repeat_projection import intersect, pair, rays
from repeat_projection._source import geometry as geo

KEYS = ("random", "grid", "windows", "ck", "edges")
LIMIT = .01


def fixed():
    choices = np.random.Generator(np.random.PCG64(271212)).uniform(-1., 1., (256, 3))
    random = choices*np.array([250., 2100., 11000.])
    grid = list(itertools.product((-250, 0, 250), (-2100, 0, 2100),
                                  (-11000, -5500, -1000, 0, 1000, 5500, 11000)))
    windows = [(e, k*256+n, h) for k in range(-7, 8)
               for e, n, h in itertools.product((-64, 0, 64), (-64, 0, 64),
                                               (-11000, -1000, 0, 1000, 11000))]
    return random, np.asarray(grid, float), np.asarray(windows, float)


def point(site, e, n, h):
    return geo.world(*geo.coordinates(site, e, n), h)


def seams(site, cam, exact):
    """Use real rays at CK knots, not the interpolated camera, to synthesize world probes."""
    box = geo.SOURCE["sites"][site]
    lon0, lat0 = np.deg2rad(box["center"])
    scale = geo.R*np.cos(np.deg2rad(box["latitude"]))
    u0, _, _ = geo.locate(exact, point(site, 0., 0., 0.))
    result = []
    for knot in cam.joins:
        for delta in (-.1, 0., .1):
            v = float(knot+delta)
            if -.5 <= v < cam.nl-.5:
                p = exact.ray(u0, v).intercept(geo.R)
                e = scale*(np.arctan2(p[1], p[0]) % (2*np.pi)-lon0)
                n = geo.R*(np.arctan2(p[2], np.hypot(*p[:2]))-lat0)
                if abs(e) <= 250 and abs(n) <= 2100:
                    result.append((e, n, 0.))
    return np.asarray(result, float).reshape(-1, 3)


def edges(site, exact):
    """Find a crossing at fixed horizontal anchors, using only the original camera."""
    lo, hi = exact.span
    result, hits = [], []
    for pad, side in itertools.product((0, 64), ("left", "right")):
        target = lo-.5+pad if side == "left" else hi-.5-pad
        for e, n in [(0, 0), *itertools.product((-250, 250), (-2100, 2100))]:
            def residual(h):
                return geo.locate(exact, point(site, e, n, h))[0]-target

            if residual(-11000.)*residual(11000.) > 0:
                continue
            root = brentq(residual, -11000., 11000., xtol=1e-8)
            slope = (residual(root+.1)-residual(root-.1))/.2
            for du in (-.015, -.001, 0., .001, .015):
                result.append((e, n, root+du/slope))
            hits.append(f"{side}_{pad}")
            break
    return np.asarray(result, float).reshape(-1, 3), hits


def inverse(cam, exact):
    """Independent full-scan test, including near both column and line limits."""
    v = np.unique(np.r_[np.linspace(-.5, cam.nl-.5001, 17),
                         (cam.joins[:, None]+[-.1, 0., .1]).ravel()])
    v = v[(v >= -.5) & (v < cam.nl-.5)]
    u = np.linspace(cam.span[0]-.5, cam.span[1]-.5001, 3)
    u, v = np.broadcast_arrays(u, v[:, None])
    h = np.broadcast_to([-11000., 0., 11000.], v.shape)
    batch = rays(cam, u, v)
    hit, ok = intersect(cam, u, v, h)
    geo.require(ok.all() and batch.valid.all(), "missing sphere hit")
    ref = [exact.ray(float(s), float(t)) for s, t in zip(u.flat, v.flat)]
    obs = np.asarray([a.center for a in ref])
    d = np.asarray([a.direction for a in ref])
    x = np.asarray([a.intercept(geo.R+z) for a, z in zip(ref, h.flat)])

    def worst(delta):
        return round(float(np.linalg.norm(delta, axis=-1).max()), 12)

    return dict(n=u.size, origin_m=worst(batch.origin.reshape(-1, 3)-obs),
                unit_chord=worst(batch.direction.reshape(-1, 3)-d),
                sphere_hit_m=worst(hit.reshape(-1, 3)-x))


def maximum(a, mask):
    return round(float(a[mask].max()), 10) if np.any(mask) else None


def compare(cam, exact, xyz):
    """Compare the raw table, without masking out mistakes or hiding fallback error."""
    p = point(cam.site, *xyz.T)
    u, v, margin = cam._solve(p)
    live = [cam.project(*xyz.T, min_margin=pad) for pad in (0., 64.)]
    ref = [geo.locate(exact, row) for row in p]
    geo.require(all(r is not None for r in ref), "unexpected unprojectable reference")
    r, t, m = np.asarray(ref).T
    inside = np.array([exact.inside(s, l) for s, l in zip(r, t)], bool)
    usable = np.flatnonzero(inside)
    solved = np.isfinite(u+v+margin)
    euclid = np.hypot(u-r, v-t)
    out = dict(n=len(p), inside=len(usable), unsolved=int((~solved).sum()),
               max_px=maximum(euclid, solved), inside_px=maximum(euclid, inside & solved),
               outside_px=maximum(euclid, ~inside & solved),
               sample_px=maximum(abs(u-r), solved), line_px=maximum(abs(v-t), solved),
               margin_px=maximum(abs(margin-m), solved))
    for pad, ans in zip((0, 64), live):
        expected = inside & (m >= pad)
        standalone = margin >= pad+.01
        out[str(pad)] = dict(eligible=int(expected.sum()),
                             near=int((abs(margin-pad) <= .01).sum()),
                             live_mismatch=int((ans.valid != expected).sum()),
                             detached_lost=int((~standalone & expected).sum()),
                             detached_false_accept=int((standalone & ~expected).sum()),
                             live_px=maximum(np.hypot(ans.sample-r, ans.line-t), inside))
        geo.require(np.isfinite(ans.sample+ans.line+ans.margin).all(), "unexpected missing point")
    return out, euclid, inside


def validate(camera, exact):
    probes, hits = edges(camera.site, exact)
    groups = [*fixed(), seams(camera.site, camera, exact), probes]
    report = dict(ck_knots=len(camera.joins), knots=len(camera.knots),
                  bytes=camera.table_bytes, min_abs_slope_m_per_line=round(camera.slope_floor, 8),
                  located_edges=hits, inverse=inverse(camera, exact))
    for kind, points in zip(KEYS, groups, strict=True):
        if not len(points):
            report[kind] = {"n": 0}
            continue
        stats, error, inside = compare(camera, exact, points)
        report[kind] = stats
        if kind == "windows":
            mid = np.abs(points[:, 2]) <= 1000
            stats["middle_valid_counts"] = (mid & inside).reshape(15, -1).sum(1).tolist()
            stats["middle_max_px"] = [maximum(e, m) for e, m in
                                      zip(error.reshape(15, -1), (mid & inside).reshape(15, -1))]
    return report


def summarize(items):
    stats = [v[k] for v in items.values() for k in KEYS if v[k]["n"]]
    masks = [item[str(pad)] for item in stats for pad in (0, 64)]
    totals = {k: sum(r[k] for r in stats) for k in ("n", "inside", "unsolved")}
    for k in ("max_px", "inside_px", "outside_px", "sample_px", "line_px", "margin_px"):
        totals[k] = max(r[k] for r in stats if r[k] is not None)
    for k in ("live_mismatch", "detached_lost", "detached_false_accept", "near"):
        totals[k] = sum(r[k] for r in masks)
    totals["live_px"] = max(r["live_px"] for r in masks if r["live_px"] is not None)
    totals["ray_count"] = sum(v["inverse"]["n"] for v in items.values())
    totals["max_sphere_hit_m"] = max(v["inverse"]["sphere_hit_m"] for v in items.values())
    totals["pass"] = (totals["max_px"] < LIMIT and totals["live_px"] < LIMIT and
                      totals["unsolved"] == totals["live_mismatch"] ==
                      totals["detached_false_accept"] == 0)
    return totals


def run():
    items = {}
    for site, epoch in itertools.product(("primary", "reserve"), "AB"):
        with pair(site, epoch) as cameras:
            for pid, cam in cameras.items():
                result = validate(cam, cam._exact)
                items[pid] = result
                print(pid, [(k, result[k]["n"], result[k].get("max_px")) for k in KEYS],
                      result["located_edges"], flush=True)
    return dict(summary=summarize(items), cameras=items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    path = HERE/"accuracy.json"
    create = parser.parse_args().record
    report = run()
    print(json.dumps(report["summary"]))
    text = json.dumps(report, allow_nan=False, indent=2)+"\n"
    if create and not path.exists():
        with path.open("x", encoding="ascii", newline="\n") as f:
            f.write(text)
    geo.require(path.read_text("ascii") == text, "accuracy record differs")
    geo.require(report["summary"]["pass"], "projection gate failed")
