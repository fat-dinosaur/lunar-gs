"""Pre-registered development only. Scoring references never enter a fit."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy

from lunargs import illumination, matching, terrain


ROOT = Path(__file__).resolve().parent
MODES = {"select": 3, "check": 9}
SUN = {"static": (0., 0.), "modest": (4., 8.), "large": (0., 65.)}
LEVELS = (1., 0.25, 4.)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def directions(offset):
    e, a = np.deg2rad(np.array([terrain.DESIGN_SUN_DEG]*2) + [(0., 0.), offset]).T
    return np.column_stack((np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)))


def fit(images, angles, gsd, lights, stage, static):
    baseline = matching.estimate(images, angles, gsd)
    fits = {"stereo": baseline}
    if static:
        out = illumination.estimate(images, angles, gsd, lights)
        for name in baseline:
            np.testing.assert_array_equal(out[name], baseline[name])
        fits["fallback"] = out
    elif stage == "select":
        for level in LEVELS:
            fits[str(level)] = illumination._refine(
                images, angles, gsd, lights, 3., 0.10, baseline, level, True)
    else:
        fits["illumination"] = illumination.estimate(images, angles, gsd, lights)
        fits["horizontal"] = illumination._refine(
            images, angles, gsd, lights, 3., 0.10, baseline, illumination._STRENGTH, False)
    return fits


def score(world, kind, result):
    height = result["height_m"]
    truth = world.ground(kind)
    inside = np.s_[8:-8, 8:-8]
    profile = world.measure(height)
    if not np.isfinite(profile) or not np.isfinite(height[inside]).all():
        raise RuntimeError("missing support for a registered metric")
    return dict(mae_m=float(np.mean(np.abs(height[inside]-truth[inside]))),
                relief_m=profile, reference_m=world.measure(truth),
                mode=result.get("mode", "stereo"), iterations=int(result.get("iterations", 0)),
                valid=int(result["valid"].sum()), saturated=int(result["saturated"].sum()))


def metrics(row):
    errors = [row[k]["relief_m"] - row[k]["reference_m"] for k in "PMF"]
    a = float(np.mean([row[k]["mae_m"] for k in "PMF"]))
    b = float(np.mean(np.abs(errors)))
    c = abs(errors[0] - errors[1])
    return dict(A=a, B=b, C=c, L=0.5*a+0.25*(b+c), M_minus_F=errors[1]-errors[2])


def evaluate(stage):
    world = terrain.Terrain.make(MODES[stage])
    records, pooled = {}, {}
    for angle in (16., 4.):
        angles = np.array([-angle, angle])
        for tag, offset in SUN.items():
            lights = directions(offset)
            rows = {}
            for kind in "PMF":
                _, images = world.observe(kind, angles, sun_offsets_deg=[(0., 0.), offset])
                fits = fit(images, angles, world.gsd, lights, stage, tag == "static")
                for label, result in fits.items():
                    rows.setdefault(label, {})[kind] = score(world, kind, result)
            for label, row in rows.items():
                row["metrics_m"] = metrics(row)
                if tag != "static":
                    pooled.setdefault(label, []).append(row["metrics_m"])
            records[f"{angle:g}_{tag}"] = rows
    avg = {label: {k: float(np.mean([m[k] for m in ms])) for k in "ABCL"}
           for label, ms in pooled.items()}
    if stage == "select":
        decision = min(LEVELS, key=lambda level: avg[str(level)]["L"])
    else:
        our = avg["illumination"]
        decision = all(our["L"] < avg[b]["L"] and all(our[k] <= avg[b][k] for k in "AC")
                       for b in ("stereo", "horizontal"))
    return dict(stage=stage, terrain=MODES[stage], cases=records, mean_m=avg, decision=decision)


def compare(fresh, saved):
    if isinstance(fresh, dict):
        assert fresh.keys() == saved.keys()
        for key in fresh:
            compare(fresh[key], saved[key])
    elif isinstance(fresh, float):
        np.testing.assert_allclose(fresh, saved, atol=1.e-6, rtol=0)
    else:
        assert fresh == saved, (fresh, saved)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=MODES)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = ROOT / (args.stage + ".json")
    if not args.verify and path.exists():
        parser.error("saved development record exists, use --verify")
    if args.stage == "check":
        selected = json.loads((ROOT / "select.json").read_text(encoding="utf-8"))
        if illumination._STRENGTH != selected["result"]["decision"]:
            parser.error("default does not match selected strength")
    paths = [__file__, ROOT / "PROTOCOL.md", terrain.__file__, matching.__file__,
             illumination.__file__]
    hashes = {Path(p).name: sha(p) for p in paths}
    start = time.perf_counter()
    report = evaluate(args.stage)
    elapsed = time.perf_counter()-start
    print(report["mean_m"], "decision", report["decision"], "seconds", elapsed)
    if args.verify:
        saved = json.loads(path.read_text(encoding="utf-8"))
        compare(report, saved["result"])
        # The public default and check-stage selection reader changed after
        # selection. Compare the current sources with the frozen check record
        # as well as the unchanged protocol, generator and stereo baseline.
        if args.stage == "select":
            frozen = json.loads((ROOT / "check.json").read_text(encoding="utf-8"))
            for name in ("PROTOCOL.md", "terrain.py", "matching.py"):
                assert saved["sha256_lf"][name] == hashes[name], name
        else:
            frozen = saved
        compare(hashes, frozen["sha256_lf"])
        print("verified")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(dict(python=sys.version.split()[0], numpy=np.__version__,
                           scipy=scipy.__version__, seconds=elapsed, sha256_lf=hashes,
                           result=report), output, allow_nan=False, indent=2)
            output.write("\n")


if __name__ == "__main__":
    main()
