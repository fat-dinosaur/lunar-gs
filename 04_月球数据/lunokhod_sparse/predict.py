"""Artificial development case 1 only. No truth file or scenario definitions."""
import argparse
import json
from pathlib import Path
import sys
import time
import csv

from lunokhod_sparse import HERE, LOCK, PIDS, PLAN, Strip, coarse, digest, np, single_cpu


def runtime(shared):
    root = shared/"04_月球数据"
    src = root/"lunokhod_orbit"/"runtime.py"
    if digest(src) != PLAN["runtime_sha256"]:
        raise ValueError("changed right camera runtime")
    sys.path.insert(0, str(root))
    try:
        from lunokhod_orbit import runtime as rt
    finally:
        sys.path.remove(str(root))
    if (Path(rt.__file__).resolve() != src or rt.R != PLAN["radius_m"]
            or rt.FRAME != PLAN["frame"] or tuple(rt.PIDS) != PIDS):
        raise ValueError("unexpected camera pair or datum")
    return rt


def inputs(shared):
    path = shared/"local/worktrees/stereo_validation/local/lunokhod_sim/dev/1/image.npz"
    if path.is_symlink() or digest(path) != PLAN["input_sha256"]:
        raise ValueError("require the original development image")
    with np.load(path, allow_pickle=False) as f:
        if (set(f.files) != {"lon_E", "lat_N", "pid", "line0", "if_image"}
                or tuple(f["pid"]) != PIDS or f["line0"].shape != (2,)):
            raise ValueError("wrong artificial input schema")
        images = f["if_image"]
        if images.shape != (2, 400, 5064):
            raise ValueError("different development strip shape")
        lon, lat = float(f["lon_E"]), float(f["lat_N"])
        strips = tuple(Strip(data, top) for data, top in zip(images, f["line0"]))
    geometry = shared/"04_月球数据/lunokhod_orbit/station_windows.csv"
    if digest(geometry) != PLAN["windows_sha256"]:
        raise ValueError("changed station windows")
    with geometry.open(encoding="utf-8-sig", newline="") as f:
        row, = [r for r in csv.DictReader(f) if abs(float(r["lon_e_deg"])-lon) <= 1e-9
                and abs(float(r["lat_n_deg"])-lat) <= 1e-9]
    if row["stable_64"] != "1":
        raise ValueError("unstable geometry window")
    return lon, lat, strips, json.loads(row["windows_64_m"])


def infer(shared):
    rt = runtime(shared)
    lon, lat, strips, bounds = inputs(shared)
    with single_cpu(), rt.pair(shared=shared, solution="grail", timing="pds3", bus="v02") as cams:
        start = time.perf_counter()
        result = coarse(cams, lon, lat, strips, bounds)
        print("seconds", round(time.perf_counter()-start, 3), result["status"],
              result["height_m"], result["row_bias_px"], flush=True)
    return dict(plan_sha256=LOCK, estimator_sha256=digest(HERE/"lunokhod_sparse.py"),
                driver_sha256=digest(HERE/"predict.py"), lon_E=lon, lat_N=lat,
                first_lines=[int(s.top) for s in strips], bounds_m=bounds, prediction=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shared", default="../../..")
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    data = (json.dumps(infer(Path(args.shared).resolve()), sort_keys=True, indent=2,
                       allow_nan=False)+"\n").encode()
    dest = HERE/"prediction.json"
    if args.freeze:
        with dest.open("xb") as f:
            f.write(data)
    if dest.read_bytes() != data:
        raise ValueError("prediction mismatch")
    print(dest.name, digest(dest))
