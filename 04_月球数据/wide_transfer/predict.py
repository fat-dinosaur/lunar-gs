"""Commit-first inference on the three named artificial strips. Only image.npz is visible here."""
import argparse
import json
from pathlib import Path
import sys
import time

from wide_coarse import HERE, PIDS, PLAN, PLAN_HASH, R, coarse, digest, np, single_cpu


def runtime(shared):
    parent = shared/"04_月球数据"
    path = parent/"lalt_orbit"/"runtime.py"
    if digest(path) != PLAN["runtime_sha256"]:
        raise RuntimeError("camera runtime changed")
    sys.path.insert(0, str(parent))
    try:
        from lalt_orbit import runtime as rt
    finally:
        sys.path.pop(0)
    if (Path(rt.__file__).resolve() != path or tuple(rt.PIDS) != PIDS or rt.R != R
            or rt.FRAME != "MOON_ME_DE421"):
        raise RuntimeError("different camera inputs")
    return rt


def load_image(shared, number):
    if number not in (1, 2, 3):
        raise ValueError("development only")
    path = shared/"local/lalt_sim/dev"/str(number)/"image.npz"
    if path.is_symlink() or digest(path) != PLAN["images"][number-1]:
        raise RuntimeError("incorrect image")
    with np.load(path, allow_pickle=False) as f:
        if (set(f.files) != {"if_image", "pid", "line0", "lon_E", "lat_N"}
                or tuple(f["pid"]) != PIDS):
            raise ValueError("wrong image schema")
        return float(f["lon_E"]), float(f["lat_N"]), f["if_image"], f["line0"]


def infer(shared):
    rt = runtime(shared)
    records = []
    with single_cpu(), rt.pair(shared=shared, solution="grail", timing="pds3") as cams:
        for i in (1, 2, 3):
            lon, lat, images, line0 = load_image(shared, i)
            start = time.perf_counter()
            result = coarse(cams, lon, lat, images, line0)
            elapsed = time.perf_counter()-start
            print(i, result["status"], result["candidates"], "s", round(elapsed, 3), flush=True)
            records.append(dict(number=i, lon_E=lon, lat_N=lat, first=line0.tolist(), **result))
    return dict(plan_sha256=PLAN_HASH, estimator_sha256=digest(HERE/"wide_coarse.py"),
                driver_sha256=digest(HERE/"predict.py"), predictions=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shared", default="../../..")
    p.add_argument("--freeze", action="store_true", help="exclusive creation, never overwrite")
    args = p.parse_args()
    result = infer(Path(args.shared).resolve())
    data = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    dest = HERE/"predictions.json"
    if args.freeze:
        with dest.open("xb") as f:
            f.write(data)
    if dest.read_bytes() != data:
        raise ValueError("predictions differ")
    print(dest.name, digest(dest))
