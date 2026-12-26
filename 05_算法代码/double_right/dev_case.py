"""Only the authorized synthetic E008 development image is read here."""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from double_right import (METHODS, PIDS, ROOT, SPACING, Strip, build_views,
                          independent_route, rt, solve_pair, station_bounds)
from double_right.diagnostics import check_projection, motion_errors


CASE = ROOT/"local/worktrees/stereo_validation/local/lunokhod_sim/dev/1"
OUTPUT = HERE/"development_prediction.json"
IMAGE_SHA = "86c0b64174edcb043e47aeae5136f555b0f252d12561a49dcf8687bb3c8270c7"


def encode(obj):
    def scalar(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       default=scalar, indent=2)+"\n").encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def identifier(a):
    x = np.ascontiguousarray(a)
    if x.dtype.hasobject:
        raise TypeError("object array")
    h = hashlib.sha256(encode([x.dtype.str, list(x.shape)]))
    h.update(x.tobytes(order="C"))
    return h.hexdigest()


def code_identity():
    names = ("PROTOCOL.md", "sources.json", "__init__.py", "bindings.py", "solver.py",
             "diagnostics.py", "dev_case.py", "test_solver.py")
    return {name: digest((HERE/name).read_bytes().replace(b"\r\n", b"\n")) for name in names}


def inputs():
    path = CASE/"image.npz"
    if path.is_symlink() or digest(path.read_bytes()) != IMAGE_SHA:
        raise ValueError("expected authorized E008 development image")
    with np.load(path, allow_pickle=False) as f:
        if (set(f.files) != {"lon_E", "lat_N", "pid", "line0", "if_image"} or
                tuple(f["pid"]) != PIDS or f["line0"].shape != (2,) or
                f["line0"].dtype.kind not in "iu"):
            raise ValueError("unexpected E008 strip schema")
        images = f["if_image"]
        if images.shape != (2, 400, 5064):
            raise ValueError("unexpected E008 strip size")
        lon, lat = float(f["lon_E"]), float(f["lat_N"])
        strips = tuple(Strip(x, int(y)) for x, y in zip(images, f["line0"]))
    return lon, lat, strips


def run():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise RuntimeError("expected single CPU thread limits")
    identities = code_identity()
    lon, lat, strips = inputs()
    bounds = station_bounds(lon, lat)
    with rt.pair(shared=ROOT, solution="grail", timing="pds3", bus="v02") as cams:
        start = perf_counter()
        record, maps = solve_pair(cams, lon, lat, strips)
        mid = perf_counter()
        result = independent_route(cams, lon, lat, strips, record, bounds)
        end = perf_counter()
        views = build_views(cams, lon, lat, strips)
        projection = check_projection(views)
        motion = motion_errors(views, maps)
        print("dense seconds", round(mid-start, 3), "sparse seconds", round(end-mid, 3))
    if (cams.model.sp.ktotal("ALL") != 0 or identities != code_identity() or
            (result["status"] == "ok") != bool(maps)):
        raise RuntimeError("unsealed prediction state")
    centers = {}
    if maps:
        for name in METHODS:
            image = maps[name]
            if image.shape != (129, 129):
                raise ValueError("wrong surface shape")
            centers[name] = float(image[64, 64]) if np.isfinite(image[64, 64]) else None
    signed = dict(sources_sha256_lf=identities, image_sha256=IMAGE_SHA, pids=PIDS,
                  line0=[s.top for s in strips], lon_E=lon, lat_N=lat, step_m=SPACING,
                  sparse_bounds_m=bounds, result=result, centers_m=centers,
                  projection_px=projection, motion_px=motion,
                  arrays={key: identifier(v) for key, v in maps.items()})
    return signed, maps


def verified():
    if not OUTPUT.is_file():
        raise FileNotFoundError("missing prediction record")
    obj, maps = run()
    if OUTPUT.read_bytes().replace(b"\r\n", b"\n") != encode(obj):
        raise RuntimeError("prediction replay changed")
    return obj, maps


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        obj, _ = verified()
    else:
        if OUTPUT.exists():
            raise FileExistsError("saved prediction exists")
        obj, _ = run()
        with OUTPUT.open("xb") as f:
            f.write(encode(obj))
    print(obj["result"]["status"], obj["result"].get("counts"))
    print("sparse", obj["result"]["sparse"]["status"])
    print(OUTPUT.name, digest(encode(obj)))


if __name__ == "__main__":
    main()
