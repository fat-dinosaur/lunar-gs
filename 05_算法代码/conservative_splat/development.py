"""Single-pass development protocol for synthetic, static-light stereo pairs."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
from scipy.ndimage import map_coordinates

from lunargs import conservative_splat as cs, matching, terrain


BASE = Path(__file__).resolve().parent
SEEDS = {"select": 3, "check": 9}
OPTIONS = {"stereo": ("stereo", 1),
           **{f"{method}{k}": (method, k) for method in ("unit", "area") for k in (1, 2, 3)}}
LABELS = ("initial", *OPTIONS)
PAIRS = ("PM", "PF", "MF")


def fit(images, angles, gsd):
    start = time.perf_counter()
    initial = matching.estimate(images, angles, gsd)
    outputs = {"initial": dict(initial, seconds=time.perf_counter()-start, folds=0,
                               mode="initial", iterations=0, evaluations=0, observations=0)}
    for label, (method, k) in OPTIONS.items():
        start = time.perf_counter()
        item = cs._solve(images, angles, gsd, 3., 0.1, method, k, initial)
        item["seconds"] = time.perf_counter()-start
        outputs[label] = item
    return outputs


def common_rmse(images, angles, gsd, z, mask):
    row, col = np.nonzero(mask)
    x = col-(z.shape[1]-1)/2
    warped = []
    for image, angle in zip(images, np.deg2rad(angles)):
        u = (z.shape[1]-1)/2 + x*np.cos(angle) - z[mask]*np.sin(angle)/gsd
        warped.append(map_coordinates(image, (row, u), order=3, mode="nearest"))
    return float(np.sqrt(np.mean((warped[0]-warped[1])**2)))


def score(world, kind, obs, angles, item, common, center):
    z = item["height_m"]
    valid = item["valid"]
    reference = world.ground(kind)
    truth = world.measure(reference)
    original_depth = world.measure(z)
    result = dict(mode=item["mode"], seconds=item["seconds"], iterations=item["iterations"],
                  evaluations=item["evaluations"], folds=item["folds"],
                  observations=item["observations"], valid_cells=int(valid.sum()),
                  common_cells=int(common.sum()), saturated=int(item["saturated"].sum()),
                  truth_depth_m=truth)
    if "image_rmse" in item and np.isfinite(item["image_rmse"]):
        result["native_rmse"] = item["image_rmse"]
    result["failed"] = bool(item["folds"] or not valid[center].all()
                            or not np.isfinite(original_depth))
    if result["failed"] or not common[center].all():
        return result
    depth = world.measure(np.where(common, z, np.nan))
    if not np.isfinite(depth):
        result["failed"] = True
        return result
    diff = np.abs(z-reference)
    err = diff[center]
    rank = np.argsort(item["confidence"][center], kind="stable")
    q = len(rank)//4
    result.update(depth_m=depth, error_m=depth-truth, mae_m=float(diff[common].mean()),
                  center_mae_m=float(err.mean()), bad_pixel_frac=float((diff[common] > 0.25).mean()),
                  low_mae_m=float(err[rank[:q]].mean()), high_mae_m=float(err[rank[-q:]].mean()),
                  low_conf=float(item["confidence"][center][rank[:q]].mean()),
                  high_conf=float(item["confidence"][center][rank[-q:]].mean()),
                  warped_rmse=common_rmse(obs, angles, world.gsd, z, common))
    return result


def group(rows):
    failed = sum(row["failed"] for row in rows.values())
    cap = sum(row["iterations"] >= 60 for row in rows.values())
    result = dict(failed=failed, capped=cap)
    if failed or any("error_m" not in row for row in rows.values()):
        return result
    e = {kind: row["error_m"] for kind, row in rows.items()}
    paired = {a+b: e[a]-e[b] for a, b in PAIRS}
    a = sum(row["mae_m"] for row in rows.values())/3
    b = sum(map(abs, e.values()))/3
    c = sum(map(abs, paired.values()))/3
    result.update(A=a, B=b, C=c, L=(a+b+c)/3, pair_m=paired,
                  pair_abs_m={key: abs(value) for key, value in paired.items()},
                  bad_depth=sum(abs(value) > 0.25 for value in e.values()))
    return result


def changes(world, fits, common):
    values = {}
    for method in ("unit", "area"):
        for first in (1, 2):
            tag = f"{method}{first}_{first+1}"
            left = fits[f"{method}{first}"]["height_m"]
            right = fits[f"{method}{first+1}"]["height_m"]
            d1 = world.measure(np.where(common, left, np.nan))
            d2 = world.measure(np.where(common, right, np.nan))
            if common.any() and np.isfinite(d1+d2):
                values[tag] = dict(mae_m=float(np.abs(left-right)[common].mean()),
                                   depth_abs_m=abs(d1-d2))
    return values


def evaluate(stage):
    world = terrain.Terrain.make(SEEDS[stage])
    center = np.zeros((world.n, world.n), bool)
    center[8:-8, 8:-8] = True
    groups = {}
    for angle in (16., 4.):
        angles = np.array([-angle, angle])
        cases = {label: {} for label in LABELS}
        stability = {}
        for kind in "PMF":
            _, obs = world.observe(kind, angles)
            fits = fit(obs, angles, world.gsd)
            common = np.logical_and.reduce([entry["valid"] for entry in fits.values()])
            for label, item in fits.items():
                cases[label][kind] = score(world, kind, obs, angles, item, common, center)
            stability[kind] = changes(world, fits, common)
        groups[f"{angle:g}"] = dict(cases=cases, stability=stability,
                                     metrics={key: group(row) for key, row in cases.items()})
    pooled = {}
    for name in LABELS:
        entries = [g["metrics"][name] for g in groups.values()]
        if all("L" in row for row in entries):
            pooled[name] = {key: sum(row[key] for row in entries)/2 for key in "ABCL"}
    if stage == "select":
        use_two = ("area2" in pooled and ("area3" not in pooled or
                   pooled["area2"]["L"] <= 1.10*pooled["area3"]["L"]))
        decision = 2 if use_two else 3
    else:
        active = f"area{cs._DEFAULT}"
        others = ("stereo", f"unit{cs._DEFAULT}")
        decision = (len(pooled) == len(LABELS) and all(pooled[active][key] < pooled[base][key]
                    for key in "ABC" for base in others))
    return dict(stage=stage, seed=SEEDS[stage], groups=groups, pooled=pooled, decision=decision)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=SEEDS)
    stage = parser.parse_args().stage
    path = BASE / (stage+".json")
    if path.exists():
        parser.error("saved stage already exists; audit the stored records instead")
    if stage == "check":
        selection = json.loads((BASE / "select.json").read_text(encoding="utf-8"))
        if selection["decision"] != cs._DEFAULT:
            parser.error("freeze the selected default first")
    files = [BASE / "PROTOCOL.md", __file__, cs.__file__, terrain.__file__, matching.__file__]
    hashes = {Path(p).name: digest(p) for p in files}
    start = time.perf_counter()
    report = evaluate(stage)
    report.update(seconds=time.perf_counter()-start, sha256_lf=hashes,
                  python=sys.version.split()[0], scipy=scipy.__version__, numpy=np.__version__)
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(stage, report["seconds"], "seconds", report["pooled"], "decision", report["decision"])


if __name__ == "__main__":
    main()
