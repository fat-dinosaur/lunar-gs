"""Compute all primary tiles first, then run separate secondary diagnostics."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from freeze_gb import HERE, centres
from gb_context import GRID, H, MID, N, PIDS, TileRejected
from gb_tiles import grid_to_moon, moon_to_grid, native_from_esu, open_tiles


def text(obj):
    return json.dumps(obj, default=lambda x: x.tolist(), ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":"))+"\n"


def describe(reader, result):
    pair, images, model, diag = result
    if not (images.dtype == np.float32 and images.shape == (2, N, N)
            and np.isfinite(images).all() and 0 <= images.min() < images.max() <= 1):
        raise AssertionError("output radiometry")
    pts = np.array([[x, y, z] for x in (0, MID, N-1) for y in (0, MID, N-1) for z in (-H, 0, H)])
    moon = grid_to_moon(pair, model, pts)
    err = abs(moon_to_grid(pair, model, moon)-pts).max()
    if err > 1e-7:
        raise AssertionError("grid round trip")
    aff = native_from_esu(pair, model, diag, (moon-model["origin_m"]) @ np.asarray(model["axes"]))
    worst, ray = 0., 0.
    for p, uv in zip(moon, aff):
        actual = reader.exact_project(model, p)
        worst = max(worst, float(np.linalg.norm(actual-uv, axis=1).max()))
        q, gap, _ = reader.intersect(model, actual)
        ray = max(ray, float(np.linalg.norm(q-p)), gap)
        raw = reader.exact_project(model, p, raw=True)
        np.testing.assert_allclose(raw[:, 1]+model["line_shifts_px"], actual[:, 1], atol=1e-8, rtol=0)
    if worst*1.25 > .1 or ray > .001:
        raise AssertionError("additional support checks")
    info = {k: v for k, v in diag.items() if k != "search"}
    return dict(model=model, b=pair.b, A=pair.A, diag=info, image_sha256=hashlib.sha256(images).hexdigest(),
                grid_max=err, extra_27_max_px=worst, extra_ray_max_m=ray)


def report_csv(results):
    buf = io.StringIO()
    fields = ("id east_m south_m lon_deg lat_deg status height_m delta_px coarse_m coarse_delta_px "
              "ncc margin knot_error_px n_support nmad_m angle0_deg angle1_deg affine_px "
              "inverse_dz_m ray_dz_m ray_gap_m validation_radius_m diagnostic_2010").split()
    writer = csv.DictWriter(buf, fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for site in centres():
        r = results[site["id"]]
        line = {**site, "status": r["status"], **r.get("search", {}),
                "diagnostic_2010": r.get("diagnostic_status", "not_run")}
        if "primary" in r:
            d = r["primary"]["diag"]
            line.update(angle0_deg=d["angles_deg"][0], angle1_deg=d["angles_deg"][1],
                        validation_radius_m=d["validation_radius_m"], **d["maxima"])
        writer.writerow({k: round(float(v), 10) if isinstance(v, (np.floating, float)) else v for k, v in line.items()})
    return buf.getvalue()


def run(local, shared):
    start = time.perf_counter()
    data, times = {}, {}
    with open_tiles(local, shared=shared) as reader:
        setup_s = time.perf_counter()-start
        for site in centres():
            key = site["id"]
            pos = site["lon_deg"], site["lat_deg"]
            r, tm = {}, {}
            data[key], times[key] = r, tm
            t = time.perf_counter()
            try:
                r["search"] = reader.locate(*pos)
            except TileRejected as exc:
                r.update(status=exc.code, search=exc.details)
            tm["search"] = time.perf_counter()-t
            if "status" not in r:
                t = time.perf_counter()
                try:
                    r.update(primary=describe(reader, reader.read(*pos)), status="ok")
                except TileRejected as exc:
                    r.update(status=exc.code, reason=exc.details)
                tm["primary"] = time.perf_counter()-t
            print(key, r["status"], round(sum(tm.values()), 2), flush=True)
        if set(reader._img) != set(PIDS[:2]):
            raise AssertionError("secondary loaded in primary stage")
        primary_hash = hashlib.sha256(text(data).encode()).hexdigest()
        print("2011 complete", primary_hash, flush=True)
        for site in centres():
            key = site["id"]
            r = data[key]
            if r["status"] != "ok":
                continue
            t = time.perf_counter()
            try:
                tile = reader.read_2010(site["lon_deg"], site["lat_deg"])
                r.update(secondary=describe(reader, tile), diagnostic_status="ok")
            except TileRejected as exc:
                r.update(diagnostic_status=exc.code, diagnostic_reason=exc.details)
            times[key]["diagnostic"] = time.perf_counter()-t
            print("2010", key, r["diagnostic_status"], flush=True)
    clock = dict(setup_s=setup_s, total_s=time.perf_counter()-start, by_site_s=times,
                 versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))
    payload = text(dict(before_2010_sha256=primary_hash, sites=data))
    print(Counter(x["status"] for x in data.values()), clock["total_s"])
    return {"results.csv": report_csv(data), "tiles.json": payload}, clock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, default=Path("."))
    parser.add_argument("--local", type=Path, default=Path("local"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs, clock = run(args.local, args.shared)
    for name, content in outputs.items():
        path = HERE/name
        if args.write:
            path.write_bytes(content.encode())
        elif path.read_bytes() != content.encode():
            raise ValueError("replay differs: "+name)
    if args.write:
        (HERE/"timing.json").write_bytes(text(clock).encode())
