"""H2 can only replay the frozen development geometry. No reserve entry point."""
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from bounds import affine_width, height_cap, shrink_test, spherical_boxes

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"coarse"
DATA = HERE.parents[1]/"06_实验与结果/protocols/A11_holdout.json"
sys.path.insert(0, str(BASE))
try:
    import a11_coarse as h1
    import coarse_match as sweep
    import coarse_io as io
finally:
    sys.path.pop(0)
for module in (h1, sweep, io):
    if Path(module.__file__).resolve().parent != BASE:
        raise ImportError("wrong coarse implementation")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config():
    path = HERE/"h2.json"
    if sha(path) != "8d879aa58ccf9bfc5d386deaa63b34f9d624ced2e9a562ac872c9a25528b595e":
        raise RuntimeError("H2 design changed")
    return json.loads(path.read_text(encoding="utf-8"))


CFG = _config()
LOW, HIGH = CFG["height_bounds_m"]
START, R = sweep.START, sweep.R
GUARD = CFG["fit_guard_m"]+CFG["extra_guard_m"]+CFG["sampling_guard_m"]
HALF = (CFG["n_axis"]-1)*CFG["spacing_m"]/2
PADDED = HALF+CFG["external_padding_m"]
H1 = (sweep.LOW, sweep.HIGH)
H2 = (LOW, HIGH)


def _rows(name):
    with (BASE/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def inputs():
    """Pin H1 and compute the design statistic only from delivered fit heights."""
    if (io.bundle_sha256() != CFG["h1_bundle"] or sha(BASE/"verification.json") != CFG["h1_report"]
            or sha(DATA) != h1.P["policy_sha256"][DATA.relative_to(HERE.parents[1]).as_posix()]):
        raise RuntimeError("source drift")
    report = json.loads((BASE/"verification.json").read_text(encoding="utf-8"))
    if report["role"] != "fit" or any(sha(BASE/k) != v for k, v in report["results"].items()):
        raise RuntimeError("unexpected development records")
    cells = _rows("cells.csv")
    h = np.array([float(c["height_m"]) for c in cells if c["status"] == "ok"])
    step = CFG["round_half_range_up_m"]
    needed = max(abs(h-START))+CFG["local_limit_m"]+CFG["curvature_margin_m"]
    half = np.ceil(needed/step)*step
    if (len(h) != 61 or H2 != (START-half, START+half) or H1 != (-2100, -1700)
            or CFG["line_offsets_px"] != [io.LINE_BIAS[p] for p in CFG["pids"]]):
        raise RuntimeError("H2 design mismatch")
    areas = json.loads(DATA.read_text(encoding="utf-8"))["regions"]
    fit, = [r for r in areas if r["role"] == "development"]
    bounds = [*fit["lon"], *fit["lat"]]
    targets = {r["id"]: (float(r["lon_deg"]), float(r["lat_deg"])) for r in _rows("blocks.csv")
               if r["id"] in CFG["slope_sites"] and r["camera"] == "LC" and r["eligible"] == "1"}
    allowed = {r["pid"]: json.loads(r["rect"]) for r in _rows("windows.csv")
               if r["id"] == CFG["array_site"] and r["sha256"]}
    if len(targets) != 4 or set(allowed) != set(CFG["pids"]):
        raise RuntimeError("incomplete fit inputs")
    return bounds, targets, allowed


def enu_offsets():
    """Row zero in the north. East and north are tangent distances in m."""
    d = CFG["spacing_m"]
    return [(j, i, i*d-HALF, HALF-j*d) for j, i in product(range(CFG["n_axis"]), repeat=2)]


def _site(lon, lat, fit):
    # Reject before constructing a planetary vector or querying any camera.
    if not (fit[0] < lon < fit[1] and fit[2] < lat < fit[3]):
        raise ValueError("fit centres only")
    unit = io.pb.geocentric(lat, lon, 1.)
    return io.build.basis(unit)


def _slope(cam, axes, site):
    origin = axes[:, 2]*(R+START)
    uv = cam.project(origin)
    if not cam.inside(*uv):
        raise ValueError("centre outside science frame")
    A = io.build.jacobian(cam, origin, axes, uv)*[1., -1., 1.]
    center, _ = cam.pose(uv[1])
    enu = (center-origin) @ axes*[1., -1., 1.]
    rows = []
    for role, search, possible in (("H1", H1, H1), ("H2", H2, H2), ("mixed", H2, H1)):
        v = affine_width(A, [2*PADDED]*2, np.ptp(search), np.ptp(possible),
                         io.LINE_BIAS[cam.pid], GUARD, CFG["image_margin_px"])
        np.testing.assert_allclose(v["slope"], enu[:2]/enu[2], atol=2.e-8, rtol=0)
        m_per_deg = np.pi/180*(R+START)*np.hypot(*axes[:2, 2])
        cap = height_cap(m_per_deg*CFG["abstract_width_deg"], v["fixed_m"][0], v["slope"][0])
        rows.append(dict(id=site, pid=cam.pid, mode=role, tilt_deg=v["tilt_deg"],
                         azimuth_deg=v["azimuth_deg"], slope_e=v["slope"][0], slope_n=v["slope"][1],
                         shift_e_m=v["line_shift_m"][0], shift_n_m=v["line_shift_m"][1],
                         min_e_m=v["lower_m"][0], rect_e_m=v["rect_m"][0], rect_n_m=v["rect_m"][1],
                         cap_common_m=cap))
    return rows


def _subset(rect, old):
    return (old[0] <= rect[0] < rect[2] <= old[2]
            and old[1] <= rect[1] < rect[3] <= old[3])


def _union(boxes):
    return [f(b[i] for b in boxes) for i, f in enumerate((min, max, min, max))]


def _windows(cams, fit, axes, lon, lat, allowed):
    """Same H2 forward windows for the narrow and the wider physical hypotheses."""
    rays = np.array([io.direction(axes, e, s) for e, s in product((-PADDED, 0., PADDED), repeat=2)])
    io.contain(fit, rays, GUARD, "padded_fit")
    scale = np.pi/180*(R+START)*np.cos(np.radians(lat))
    summary, views = [], {}
    for name, envelope in (("H1", H1), ("H2", H2)):
        points = np.vstack([(R+h)*rays for h in (START, *envelope)])
        # The existing planner checks H1 inverse support even for H2.
        views[name] = [io.plan_view(cam, points, fit, GUARD-1, io.LINE_BIAS[cam.pid]) for cam in cams]
        for view in views[name]:
            if not _subset(view["rect"], allowed[view["cam"].pid]):
                raise ValueError("outside previously read L05 window")
    for mode, forward, back in (("H1", "H1", H1), ("H2", "H2", H2), ("mixed", "H2", H1)):
        inside, outside = [], []
        for view in views[forward]:
            r = [R+h for h in back]
            inner, outer = spherical_boxes(view["cam"], view["rect"], view["line_bias"], r, lon)
            inside.append(shrink_test(inner, fit, GUARD, r[0]))
            outside.append(shrink_test(outer, fit, GUARD, r[0]))
        for idx, pid in enumerate([*CFG["pids"], "union"]):
            ib = inside[idx] if idx < 2 else _union(inside)
            ob = outside[idx] if idx < 2 else _union(outside)
            summary.append(dict(mode=mode, pid=pid, witness_e_m=(ib[1]-ib[0])*scale,
                                outer_e_m=(ob[1]-ob[0])*scale,
                                outer_n_m=(ob[3]-ob[2])*(R+START)*np.pi/180,
                                west_m=(lon-ob[0])*scale, east_m=(ob[1]-lon)*scale,
                                width_budget_m=CFG["abstract_width_deg"]*scale,
                                outer_deg=ob[1]-ob[0]))
    return views["H2"], summary


def _search(projectors):
    """Narrow H2 candidate schedule. H1 score, ranking and quality stay unchanged."""
    for p in projectors:
        for h in (START, LOW, HIGH):
            p.check_corners(h)
    step = h1.P["levels"][0][1]
    ds = np.arange(step, HIGH-START+step, step)
    heights = START+np.r_[0., np.column_stack((-ds, ds)).ravel()]
    if heights.min() != LOW or heights.max() != HIGH:
        raise RuntimeError("endpoint omission")
    coarse, _ = sweep.score(projectors, heights, 0)
    peaks = []
    for seed in sweep.rank_peaks(heights, coarse):
        value, clipped = heights[seed], False
        for k, (radius, step, _) in enumerate(h1.P["levels"][1:], start=1):
            n = round(radius/step)
            levels = np.round(value+step*np.arange(-n, n+1), 6)
            levels = levels[(levels >= LOW) & (levels <= HIGH)]
            corr, cv = sweep.score(projectors, levels, k)
            j = int(np.argmax(corr))
            clipped |= j in (0, len(levels)-1)
            value = levels[j]
        peaks.append((float(corr[j]), float(value), float(cv[j]), clipped))
    peaks.sort(key=lambda x: -x[0])
    score, height, texture, edge = peaks[0]
    rival = next((p for p in peaks[1:] if abs(p[1]-height) >= h1.P["peak_separation_m"]), None)
    margin = score-rival[0] if rival else 0.
    for p in projectors:
        p.check_corners(height)
    status = sweep.quality(height, score, texture, margin, edge)
    reserve = CFG["local_limit_m"]+CFG["curvature_margin_m"]
    if not LOW+reserve <= height <= HIGH-reserve:
        status = "h2_edge"
    return dict(status=status, candidate_m=height, zncc=score, min_cv=texture, gap=margin,
                runner_m=rival[1] if rival else None, max_project_px=max(p.max_px for p in projectors))


def _cell(views, axes, j, i, east, north):
    unit = io.direction(axes, east, -north)
    lat, lon, _ = io.pb.geographic(unit)
    row = dict(row=j, col=i, east_m=east, north_m=north, lon_deg=lon, lat_deg=lat)
    basis = io.build.basis(unit)
    try:
        row.update(_search([sweep.Projector(v, basis) for v in views]))
        if row["status"] == "ok":
            row.update(h1.local_inputs(views, basis, row["candidate_m"]))
    except sweep.Reject as exc:
        row.update(status=exc.code)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        row.update(status="local_failure", reason=str(exc))
    return row


def run_fit(local, *, images=False):
    """Only the frozen fit IDs. No user-supplied coordinates, roles or height overrides."""
    fit, targets, allowed = inputs()
    with io.cameras(local) as all_cams:
        cams = [all_cams[pid] for pid in CFG["pids"]]
        slopes = []
        for key, location in targets.items():
            for cam in cams:
                slopes.extend(_slope(cam, _site(*location, fit), key))
        lon, lat = targets[CFG["array_site"]]
        axes = _site(lon, lat, fit)
        views, widths = _windows(cams, fit, axes, lon, lat, allowed)
        cells = []
        if images:
            for view in views:
                io.load_view(Path(local)/"imagery", view)
            cells = [_cell(views, axes, *x) for x in enu_offsets()]
        return dict(slopes=slopes, widths=widths, cells=cells,
                    windows=[dict(pid=v["cam"].pid, rect=v["rect"], sha256=v.get("sha256"))
                             for v in views])
