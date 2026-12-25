"""E008 image-only dual-right wide search, stereo and four matched refinements."""
import csv
import json
from numbers import Integral, Real

import numpy as np

from .bindings import (DATA, METHODS, N, PIDS, SPACING, UPDATES, Strip, core,
                       forward, inverse, rt, sparse)


KERNELS = {"-85": "lro_es_04_grgm900c_l600.bsp",
           "-85000": "lrosc_2013021_2013032_v02.bc",
           "-85610": "lrolc_2012366_2013032_v09.bc"}


def check_pair(cams):
    if tuple(cams) != PIDS:
        raise ValueError("expected E008 right camera order")
    for pid in PIDS:
        c = cams[pid]
        if (c.pid != pid or c.id != -85610 or c.span != (24, 5024) or
                (c.nl, c.ns) != (52224, 5064) or c.pitch != -0.007 or
                abs(c.period-0.0008534232) > 1.e-14):
            raise ValueError("wrong native right camera")
        if any(cams.coverage[pid][k]["file"] != f for k, f in KERNELS.items()):
            raise ValueError("wrong SPK or CK for E008")
    if cams.model.sp.ktotal("ALL") != 13:
        raise ValueError("require an active E008 camera context")


def _location(lon, lat):
    if (not all(isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v)
                for v in (lon, lat)) or abs(lat) >= 90.):
        raise ValueError("expected finite degrees at a nonpolar site")
    return float(lon), float(lat)


def native_strips(strips):
    """Keep absolute CDR indices. Science margins must never enter a convolution."""
    if len(strips) != 2:
        raise ValueError("expected exactly two strips")
    out = []
    for st in strips:
        a = np.asarray(st.data)
        if (a.shape != (400, 5064) or a.dtype.kind != "f" or np.ma.isMaskedArray(st.data)
                or any(isinstance(v, bool) or not isinstance(v, Integral) for v in (st.top, st.left))
                or st.left != 0 or not 0 <= st.top <= 52224-400):
            raise ValueError("expected an unflipped native 400 by 5064 floating strip")
        data = np.where(np.isfinite(a), a, np.nan)
        data[:, :24] = np.nan
        data[:, 5024:] = np.nan
        out.append(Strip(data, int(st.top)))
    return tuple(out)


def build_views(cams, lon, lat, strips):
    """Include detector support through the full +/-36 and +/-4 row search."""
    check_pair(cams)
    lon, lat = _location(lon, lat)
    point = rt.world(lon, lat)
    half = 245
    for i, pid in enumerate(PIDS):
        row = cams[pid].project(point)[1]
        top = strips[i].top
        half = max(half, int(np.ceil(max(abs(row-top), abs(row-top-399)))) + 40*i+2)
    return rt.build(core, cams, lon, lat, half=half)


def distinct_rivals(q, refined):
    """Diagnostic only. Keep the strongest member of each local competitor group."""
    out = []
    def separate(a, b):
        return (abs(a["height_m"]-b["height_m"]) > 20.
                or abs(a["bias_px"]-b["bias_px"]) > 3.)
    for p in sorted((p for p in refined if p is not None), key=lambda x: -x["score"]):
        if separate(p, q) and all(separate(p, old) for old in out):
            out.append(p)
    return out


def optimize(a):
    """Same methods and settings as E007, with one consistent horizontal spacing."""
    out = dict(a)
    params = dict(gsd_m=SPACING, steps=40, device="cpu", max_abs_m=60., max_update_m=2.5,
                  anchor=0.00020, curvature=0.00065, affine=True)
    args = (a["images"], a["residual_init_m"], a["slopes"])
    mask = np.isfinite(a["stereo"])
    for name in UPDATES:
        if name in ("prior", "gs"):
            fit = forward.refine(*args, **params, photo=name == "gs")
        else:
            loss = {"inverse": "pair", "joint": "joint"}[name]
            fit = inverse.refine(*args, **params, photo=True, method=loss, kernel="cubic",
                                 mismatch=False)
        out[name] = fit["residual_m"]+a["plane"]
        for field in ("valid", "usable", "coverage"):
            out[name+"_"+field] = fit[field]
        if not np.array_equal(mask, np.isfinite(out[name])):
            raise ValueError("refinement changed the initial support")
        if np.any(np.abs(out[name][mask]-a["stereo"][mask]) > 2.501):
            raise ValueError("update outside trust region")
    if not all(np.array_equal(out["gs_valid"], out[k+"_valid"]) for k in UPDATES):
        raise ValueError("different initial support across methods")
    out["fixed"] = mask & out["gs_valid"]
    out["common"] = np.logical_and.reduce([mask]+[out[k+"_usable"] for k in UPDATES])
    for k in METHODS[1:]:
        out[k+"_inside"] = core.orientation(out[k], out["plane"], out["slopes"], step=SPACING)
        out["common"] &= out[k+"_inside"]
    return out


def solve_pair(cams, lon, lat, strips):
    """Return (result, maps). Caller owns the open rt.pair context and storage.

    Native image order is PIDS. Positive bias means measured minus nominal
    second line. All height outputs, including the plane, are radial metres.
    Use maps["common"] for matched comparisons. Failures return empty maps.
    """
    native = native_strips(strips)
    views = build_views(cams, lon, lat, native)
    result = core.search(views, native)
    if "refined_challengers" in result:
        q = result["modes"]["balanced"]["refined"][0]
        result["distinct_challengers"] = distinct_rivals(q, result["refined_challengers"])
    if result["status"] != "ok":
        return result, {}
    q = result["chosen"]
    try:
        a = core.initial(views, native, q["height_m"], q["bias_px"])
    except ValueError as exc:
        if str(exc) not in core.DOMAINS:
            raise
        return {**result, "status": str(exc)}, {}
    maps = optimize(a)
    counts = {k: int(maps[k].sum()) for k in ("fixed", "common")}
    counts["stereo"] = int(np.isfinite(maps["stereo"]).sum())
    counts.update({k: int(maps[k+"_usable"].sum()) for k in UPDATES})
    counts.update({k+"_inside": int(maps[k+"_inside"].sum()) for k in METHODS[1:]})
    return {**result, "counts": counts}, maps


def station_bounds(lon, lat):
    """Stable 64 px intervals for the sparse post-check, never for dense search."""
    lon, lat = _location(lon, lat)
    path = DATA/"lunokhod_orbit"/"station_windows.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if abs(float(r["lon_e_deg"])-lon) <= 1.e-9
                and abs(float(r["lat_n_deg"])-lat) <= 1.e-9]
    if len(rows) != 1 or rows[0]["stable_64"] != "1":
        return []
    return json.loads(rows[0]["windows_64_m"])


def sparse_witness(cams, lon, lat, strips, bounds, chosen=None):
    """Independent E008 D1 estimate. Does not rescue, veto or seed the dense path."""
    check_pair(cams)
    lon, lat = _location(lon, lat)
    raw = sparse.coarse(cams, lon, lat, native_strips(strips), bounds)
    out = dict(raw, comparison="unavailable", bias_px=None, support=0)
    if raw["status"] == "ok":
        h, bias = float(raw["height_m"]), float(raw["row_bias_px"])
        if not np.isfinite((h, bias)).all():
            raise ValueError("invalid sparse solution")
        out.update(height_m=h, bias_px=bias, support=int(raw["support"]["n"]),
                   plane_fit=raw["support"])
        if chosen is not None:
            conflict = abs(h-chosen["height_m"]) > 30. or abs(bias-chosen["bias_px"]) > 1.5
            out["comparison"] = "conflict" if conflict else "consistent"
    return out


def independent_route(cams, lon, lat, strips, result, bounds=None):
    """E007-compatible wrapper. Sparse disagreement is only a diagnostic."""
    if bounds is None:
        bounds = station_bounds(lon, lat)
    choice = result.get("chosen") if result["status"] == "ok" else None
    other = sparse_witness(cams, lon, lat, strips, bounds, choice)
    return {**result, "sparse": other}
