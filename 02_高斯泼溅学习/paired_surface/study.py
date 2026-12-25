"""Study driver. Only this scoring layer can see either world labels or references."""
import os
import sys

sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import unittest

import numpy as np
import scipy
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CODE = ROOT / "05_算法代码"
TEST = CODE / "tests/test_pyramid_paired_surface.py"
PINS = {
    "terrain": "3faa4e2ba675040dde1aa27c1ca2da22a8f3f894610e53cdfe4dcfc0a00c999c",
    "pyramid": "10417c4bdef20cf0a44861f0ce3fccafd15b64aa68751106e9ea1b7fd7a44e91",
}
DEV = ((8, 16, False), (12, 4, False), (12, 16, True))
FINAL = tuple(itertools.product((8, 12), (4, 16), (False, True)))
KINDS = ("P", "M", "F")
OPTIONS = dict(steps=60, seed=11, device="cpu", detector_sigma_px=.65, noise_sd=.015, chunk_rows=32)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def hash_arrays(*arrays):
    sha = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        sha.update(str((a.shape, a.dtype.str)).encode())
        sha.update(a.tobytes())
    return sha.hexdigest()


def modules(deps):
    deps = deps.resolve()
    src = (CODE / "src").resolve()
    for name, pin in PINS.items():
        require(digest(deps / "lunargs" / (name+".py")) == pin, "dependency drift: "+name)
    sys.path.insert(0, str(src))
    import lunargs
    if deps != src:
        lunargs.__path__.append(str(deps / "lunargs"))
    from lunargs import paired_surface, terrain
    for mod, folder in ((paired_surface, src), (terrain, deps), (paired_surface.pyramid, deps)):
        require(Path(mod.__file__).resolve().parent == folder / "lunargs", "wrong import location")
    return paired_surface, terrain


def tests():
    spec = importlib.util.spec_from_file_location("test_pyramid_paired_surface", TEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and result.testsRun >= 6, "unit checks failed")


def manifest(solver):
    paths = (HERE / "plan.md", HERE / "study.py", TEST, Path(solver.__file__), HERE / "dev3.csv")
    return dict(dependencies=PINS, files={p.name: digest(p) for p in paths},
                python=sys.version.split()[0], numpy=np.__version__, torch=str(torch.__version__),
                scipy=scipy.__version__, options=OPTIONS, threads=torch.get_num_threads(),
                interop=torch.get_num_interop_threads(), development=3, held_out=9)


def infer(solver, images, angles, spacing):
    fields, starts = {}, []
    for mode in solver.MODES:
        result = solver.fit_scene(images, angles, spacing, mode=mode, **OPTIONS)
        names = ("init_m", "init_mean_m", "init_gray", "init_weights", "sensor_mask", "pair_mask")
        starts.append(hash_arrays(*(result[k] for k in names)))
        if mode == "geometry":
            require(np.array_equal(result["gray"], result["init_gray"]), "geometry updated radiance")
        if "init" not in fields:
            fields["init"] = result["init_m"]
        fields[mode] = result["centers_m"]
    require(len(set(starts)) == 1, "unmatched initialization")
    return fields, starts[0], result["sensor_mask"], result["pair_mask"]


def condition(solver, terrain, seed, diameter, angle, changed):
    require(seed in (3, 9), "unexpected terrain")
    scene = terrain.Terrain.make(seed, diameter, n=64, gsd_m=.5)
    sensor = terrain.Sensor(subpixels=3, detector_sigma_px=.65, noise_sd=.015)
    angles = (-angle, angle)
    offset = (4, 8) if changed else (0, 0)
    predictions, hashes = {}, {}
    for kind in KINDS:
        _, observation = scene.observe(kind, angles, sensor=sensor, noise_seed=(seed << 8)+diameter,
                                       sun_offsets_deg=((0, 0), offset))
        data = np.ascontiguousarray(observation, dtype="<f4")
        data.setflags(write=False)
        fields, init, sensor_mask, pair_mask = infer(solver, data, angles, scene.gsd)
        predictions[kind] = fields
        hashes["input_"+kind] = hash_arrays(data)
        hashes["initial_"+kind] = init

    # Only after all separate fits do the worlds meet in the scoring code.
    area = np.zeros((scene.n, scene.n), dtype=bool)
    area[8:-8, 8:-8] = True
    common = area.copy()
    for fields in predictions.values():
        for h in fields.values():
            require(h.shape == area.shape, "invalid height grid")
            common &= np.isfinite(h)
    rim, floor = scene.regions()
    require(not ((rim | floor) & ~area).any(), "scoring zones cross the evaluation edge")
    fractions = [float(common[mask].mean()) for mask in (area, rim, floor)]
    require(min(fractions[1:]) >= .75, "sparse support, no condition can be dropped")
    truth = {kind: scene.ground(kind) for kind in KINDS}

    def depth(h):
        return scene.measure(np.where(common, h, np.nan), minimum=.75)

    for method in predictions["P"]:
        row = dict(seed=seed, diameter_m=diameter, angle_deg=angle,
                   light="changed" if changed else "same", method=method, coverage=fractions[0],
                   rim_coverage=fractions[1], floor_coverage=fractions[2],
                   sensor_fraction=float(sensor_mask.mean()), pair_fraction=float(pair_mask.mean()))
        for kind in KINDS:
            h = predictions[kind][method]
            row["own_"+kind] = float(np.isfinite(h[area]).mean())
            row["truth_"+kind] = depth(truth[kind])
            row["pred_"+kind] = depth(h)
            row["abs_"+kind] = abs(row["pred_"+kind] - row["truth_"+kind])
            row["mae_"+kind] = float(np.abs(h[common]-truth[kind][common]).mean())
        row["loss_m"] = abs((row["pred_P"]-row["pred_M"])-(row["truth_P"]-row["truth_M"]))
        row["heights"] = hash_arrays(*(predictions[k][method] for k in KINDS))
        yield row | hashes


def write(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


METRICS = ("loss_m", "abs_P", "abs_M", "abs_F", "mae_P", "mae_M", "mae_F", "coverage")


def summarize(path, plan, seed, modes):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [(int(r["seed"]), int(r["diameter_m"]), int(r["angle_deg"]), r["light"], r["method"])
            for r in rows]
    expect = [(seed, d, a, "changed" if b else "same", m) for d, a, b in plan for m in modes]
    require(keys == expect, "unexpected rows")
    for r in rows:
        for k in KINDS:
            expected = abs(float(r["pred_"+k])-float(r["truth_"+k]))
            require(expected == float(r["abs_"+k]), "wrong absolute depth error")
            require(1 >= float(r["own_"+k]) >= float(r["coverage"]), "invalid own coverage")
        l = abs((float(r["pred_P"])-float(r["pred_M"])) -
                (float(r["truth_P"])-float(r["truth_M"])))
        require(l == float(r["loss_m"]), "wrong paired loss")
        require(all(np.isfinite(float(r[k])) for k in METRICS), "nonfinite score")
        require(min(float(r[k]) for k in ("rim_coverage", "floor_coverage")) >= .75, "coverage")
    for start in range(0, len(rows), len(modes)):
        block = rows[start:start+len(modes)]
        for field in ("input_", "initial_", "truth_"):
            for k in KINDS:
                require(len({r[field+k] for r in block}) == 1, "unpaired arms")
    result = []
    for light in ("same", "changed", "all"):
        for mode in modes:
            selected = [r for r in rows if r["method"] == mode and light in ("all", r["light"])]
            mean = {k: float(np.mean([float(r[k]) for r in selected])) for k in METRICS}
            result.append(dict(light=light, method=mode, n=len(selected), **mean))
    return result


def verdict(summary):
    all_rows = {r["method"]: r for r in summary if r["light"] == "all"}
    j, g, a = (all_rows[m] for m in ("joint", "geometry", "gaussian"))
    criteria = dict(primary=j["loss_m"] < min(g["loss_m"], a["loss_m"]),
                    coverage=j["coverage"] >= max(g["coverage"], a["coverage"]))
    for measure in METRICS[1:-1]:
        criteria[measure] = j[measure] <= min(g[measure], a[measure]) + .02
    return criteria | {"pass": all(criteria.values())}


def run(action, deps):
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "CPU thread cap")
    solver, terrain = modules(deps)
    modes = ("init",) + solver.MODES
    freeze = HERE / "freeze.json"
    dev, final = HERE / "dev3.csv", HERE / "held9.csv"
    if action in ("test", "freeze", "check"):
        tests()
        if action == "test":
            return
    if action in ("evaluate", "check"):
        require(json.loads(freeze.read_text(encoding="utf-8")) == manifest(solver), "freeze mismatch")
    if action in ("develop", "evaluate"):
        seed, plan, path = (3, DEV, dev) if action == "develop" else (9, FINAL, final)
        require(not path.exists() and (seed == 9 or not freeze.exists()), "use a clean copy")
        rows = []
        for item in plan:
            print("terrain", seed, item, flush=True)
            rows.extend(condition(solver, terrain, seed, *item))
        modules(deps)
        write(path, rows)
        print(summarize(path, plan, seed, modes)[-1])
    if action == "freeze":
        summary = summarize(dev, DEV, 3, modes)
        require(all(r["coverage"] == 1 for r in summary), "incomplete development run")
        with freeze.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(manifest(solver), f, indent=2)
            f.write("\n")
        print("frozen", digest(freeze))
    if action in ("evaluate", "check"):
        require(json.loads(freeze.read_text(encoding="utf-8")) == manifest(solver), "freeze drift")
        summary = summarize(final, FINAL, 9, modes)
        target = HERE / "summary9.csv"
        if action == "evaluate":
            write(target, summary)
        with target.open(encoding="utf-8", newline="") as f:
            require(list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in summary],
                    "aggregate mismatch")
        print(verdict(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("test", "develop", "freeze", "evaluate", "check"))
    parser.add_argument("--deps", type=Path, default=CODE / "src")
    args = parser.parse_args()
    run(args.action, args.deps)
