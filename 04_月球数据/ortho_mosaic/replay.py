"""Reconstruct exactly the central 25 patches inside the original H1 fit window."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import scipy
import spiceypy

from ortho_mosaic import (Mosaic, Scope, Tile, PLANE, R0, GROSS, directions, disk_nodes,
                          enu_axes, footprint, regular_grid)
from radial import MULTIPLE, NODATA, SINGULAR, NO_SUPPORT, NO_ROOT

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"coarse"
SRC = HERE.parents[1]/"05_算法代码/src"
sys.path[:0] = [str(BASE), str(SRC)]
try:
    import a11_coarse as h1
    import coarse_io as sensor
    from lunargs import sweep
finally:
    del sys.path[:2]
if (Path(h1.__file__).resolve().parent != BASE or Path(sweep.__file__).resolve().parent != SRC/"lunargs"):
    raise ImportError("project readers required")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def config():
    if digest(HERE/"design.json") != "721143c0dbad2fd1e79d948fd08b83707392daffc3f8366bd25e3a54806c0f7e":
        raise ValueError("design changed")
    cfg = json.loads((HERE/"design.json").read_text(encoding="utf-8"))
    report = BASE/"verification.json"
    if sensor.bundle_sha256() != cfg["h1_bundle"] or digest(report) != cfg["h1_report"]:
        raise ValueError("H1 source changed")
    data = json.loads(report.read_text(encoding="utf-8"))
    if data["role"] != "fit" or digest(BASE/"windows.csv") != data["results"]["windows.csv"]:
        raise ValueError("fit window mismatch")
    return cfg


def keys():
    return [f"r{j}c{i}" for j in range(5) for i in range(5)]


def load_fit(local, cfg):
    key, camera, lon, lat, side = next(x for x in h1.P["blocks"] if x[0] == cfg["block"])
    with (BASE/"windows.csv").open(encoding="utf-8", newline="") as f:
        windows = {w["pid"]: w for w in csv.DictReader(f) if w["id"] == key}
    if len(windows) != 2 or any(not w["sha256"] for w in windows.values()):
        raise ValueError("both documented fit windows required")
    boxes = np.array([json.loads(w["box"]) for w in windows.values()])
    scope = Scope("fit", key, (boxes[:, 0].min(), boxes[:, 1].max(),
                               boxes[:, 2].min(), boxes[:, 3].max()))
    center = sensor.pb.geocentric(lat, lon, 1.)
    scope.require(center)
    axes = sensor.build.basis(center)
    bank = {}
    with sensor.cameras(local) as cams:
        # Only the previously admitted H1 rectangles. Verify the enclosing
        # ground boxes again before opening the first CDR.
        bounds = [scope.box_deg[0]-1.e-9, scope.box_deg[1]+1.e-9,
                  scope.box_deg[2]-1.e-9, scope.box_deg[3]+1.e-9]
        Scope("fit", key, tuple(bounds))
        pts = sensor.planning_points(axes, side, bounds, h1.P["fit_guard_m"])
        views = []
        for prefix in h1.P["scene_prefix"]:
            pid = prefix+camera
            v = sensor.plan_view(cams[pid], pts, bounds, h1.P["fit_guard_m"], sensor.LINE_BIAS[pid])
            if v["rect"] != json.loads(windows[pid]["rect"]):
                raise ValueError("unapproved rectangle")
            views.append(v)
        for v in views:
            sensor.load_view(Path(local)/"imagery", v)
            if v["sha256"] != windows[v["cam"].pid]["sha256"]:
                raise ValueError("changed CDR data")
        for j in range(5):
            for i in range(5):
                unit = directions(center, [(i-2)*12., (2-j)*12.])
                scope.require(unit)
                c = {}
                h1.estimate(views, c, sensor.build.basis(unit))
                bank[f"r{j}c{i}"] = c
            print("fit row", j, [bank[f"r{j}c{i}"]["status"] for i in range(5)], flush=True)
    return center, scope, bank


def synthetic_height(unit, center):
    """One radial graph defined independently of the individual local charts."""
    v = unit @ enu_axes(center)
    e, n = np.moveaxis(PLANE*v[..., :2]/v[..., 2, None], -1, 0)
    pit = np.exp(-((e-6.)**2+(n+1.)**2)/(2*3.2**2))
    return PLANE-R0 + .018*e-.011*n-1.4*pit+.24*np.sin(e/3.7)*np.cos(n/4.1)


def render_surface(cell, center):
    """Intersect each fixed chart column with the synthetic radial graph."""
    pair, model = cell["pair"], cell["model"]
    axes, origin = np.array(model["axes"]), np.array(model["origin_m"])
    row, col = np.indices((64, 64), dtype=float)
    xy = np.stack([col-31.5, row-31.5], axis=-1)*.6
    z = np.zeros((64, 64))
    for _ in range(8):
        p = origin+pair.ground(np.dstack([xy, z])) @ axes.T
        r = np.linalg.norm(p, axis=-1)
        delta = synthetic_height(p/r[..., None], center)-(r-R0)
        z += delta
    if not np.max(abs(delta)) < 1.e-8 or np.max(abs(z)) > 11.75:
        raise ValueError("synthetic chart generation")
    return z


def _summary(values):
    a = np.abs(values)
    return dict(n=a.size, mean_abs_m=float(a.mean()) if a.size else None,
                p95_abs_m=float(np.percentile(a, 95)) if a.size else None,
                max_abs_m=float(a.max()) if a.size else None)


def measure(mosaic, center, case, cfg):
    unit = regular_grid(center, cfg["output_n"])
    q = mosaic.query(unit)
    owner, ok = q["owner"], q["ok"]
    truth = synthetic_height(unit, center) if case != "cdr_sweep" else None
    metrics = []
    for method in ("nearest_m", "cosine_m"):
        h = q[method]
        diff = h-truth if truth is not None else h
        seam, interior = [], []
        planned_edges = 0
        for axis in (0, 1):
            def sides(a):
                x = np.moveaxis(a, axis, 0)
                return x[:-1], x[1:]
            i, j = sides(owner)
            covered = (i >= 0) & (j >= 0)
            planned_edges += int((covered & (i != j)).sum())
            u, v = sides(diff)
            a, b = sides(ok)
            use = covered & a & b
            seam.append((v-u)[use & (i != j)])
            interior.append((v-u)[use & (i == j)])
        groups = dict(seam=np.concatenate(seam), interior=np.concatenate(interior))
        if truth is not None:
            groups["pixels"] = diff[ok]
        for kind, values in groups.items():
            metrics.append(dict(case=case, method=method, kind=kind, truth=int(truth is not None),
                                planned_seams=planned_edges, **_summary(values)))
    flags = {name: int(np.count_nonzero(q["flags"] & bit)) for name, bit in
             (("outside", NO_SUPPORT), ("nodata", NODATA), ("no_root", NO_ROOT),
              ("multiple", MULTIPLE), ("singular", SINGULAR), ("gross", GROSS))}
    overlap = ok & (q["contributors"] >= 2)
    summary = dict(n=int(ok.size), valid=int(ok.sum()), flags=flags,
                   spread=_summary(q["spread_m"][overlap]))
    disks = []
    for e, n in cfg["disk_en_m"]:
        ctr = directions(center, [e, n])
        for nr, nt in cfg["quadrature"]:
            offsets, weights = disk_nodes(cfg["disk_radius_m"], nr, nt)
            nodes = directions(ctr, offsets)
            out = footprint(mosaic, nodes, weights)
            ref = float(np.sum(synthetic_height(nodes, center)*weights)) if truth is not None else None
            disks.append(dict(case=case, east_m=e, north_m=n, nr=nr, ntheta=nt,
                              synthetic_mean_m=ref, **out))
    return summary, metrics, disks


def encode(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return buf.getvalue()


def run(local):
    cfg = config()
    center, scope, cells = load_fit(local, cfg)
    failed = {k: v["status"] for k, v in cells.items() if v["status"] != "ok"}
    if failed:
        raise RuntimeError(f"missing planned geometry, full plan refused: {failed}")
    series = {"synthetic": [], "checker": [], "cdr_sweep": []}
    local_rows = []
    for k, c in cells.items():
        pair = c["pair"]
        model = c["model"]
        z = render_surface(c, center)
        signed = (-1)**(int(k[1])+int(k[3]))*cfg["synthetic_bias_m"]
        observed = sweep.estimate(c["images"], pair.angles_deg, cfg["grid_m"], cfg["sweep"])
        for case, height in zip(series, (z, z+signed, observed), strict=True):
            series[case].append(Tile(k, scope, pair, model, height))
        local_rows.append(dict(key=k, zero_m=c["height_m"], shear=pair.shear, bias_m=signed,
                               finite_sweep=int(np.isfinite(observed).sum()),
                               image_sha256=sensor.sha(c["images"].tobytes())))
    metrics, disks, summaries = [], [], {}
    for case, tiles in series.items():
        summaries[case], m, d = measure(Mosaic(tiles, keys()), center, case, cfg)
        metrics.extend(m)
        disks.extend(d)
    files = {"charts.csv": encode(local_rows), "errors.csv": encode(metrics), "disks.csv": encode(disks)}
    summary = dict(id=cfg["id"], cases=summaries, h1_bundle=sensor.bundle_sha256(),
                   versions=dict(numpy=np.__version__, scipy=scipy.__version__, spiceypy=spiceypy.__version__),
                   sources={s: digest(HERE/s) for s in ("design.json", "radial.py",
                                                         "ortho_mosaic.py", "replay.py")},
                   sweep_sha256=digest(Path(sweep.__file__)),
                   records={k: sensor.sha(v.encode()) for k, v in files.items()})
    files["report.json"] = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False)+"\n"
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local", required=True, type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args()
    for name, content in run(args.local).items():
        if args.write:
            (HERE/name).write_text(content, encoding="utf-8", newline="\n")
        elif (HERE/name).read_bytes() != content.encode():
            raise SystemExit("difference in "+name)
    print("fit results written" if args.write else "PASS: fit replay")
