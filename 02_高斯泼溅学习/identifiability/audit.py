"""Read an E000 repository without writing to it. Outputs stay beside this script."""
import sys

sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from independent import Reconstruction
from risk import GAINS, SHIFT_PX, nuisance, pooled, selective

HERE = Path(__file__).resolve().parent
SRC = Path("05_算法代码/src")
PROTOCOL = Path("06_实验与结果/protocols/E000.json")
INPUTS = (SRC/"lunargs/scene.py", SRC/"lunargs/oracle.py", PROTOCOL)


def hashes(root):
    return {p.name: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in INPUTS}


def load_reference(root):
    cfg = json.loads((root/PROTOCOL).read_text(encoding="utf-8"))
    if (cfg["id"], cfg["version"], cfg["camera"]) != ("E000", 1, "local_orthographic"):
        raise ValueError("expected E000 v1 local_orthographic")
    sys.path.insert(0, str(root/SRC))
    from lunargs import oracle, scene
    if [Path(mod.__file__).resolve() for mod in (scene, oracle)] != [root/p for p in INPUTS[:2]]:
        raise RuntimeError("unexpected lunargs import")
    return cfg, oracle, scene


def full_raster(p, m, sigma):
    """Independent raw-vector check on one nondegenerate pair, 2048 trials per class."""
    rng = np.random.default_rng(820241)
    counts = []
    for truth, other in ((p, m), (m, p)):
        errors = 0
        for _ in range(32):
            y = truth + rng.normal(0, sigma, (64, *truth.shape))
            dist = lambda mu: np.square(y-mu).sum(axis=(1, 2, 3))
            errors += int((dist(other) < dist(truth)).sum())
        counts.append(errors)
    return counts


def risks(p, m, sigma, depth):
    d = np.linalg.norm(p - m)/sigma
    off, gain, affine, sw, sg, jw, jg = nuisance(p, m, sigma)
    if not (jg <= jw + 1e-8 and jw <= min(sw, affine) + 1e-8 and sg <= sw + 1e-8
            and sw <= d + 1e-8 and affine <= min(off, gain) + 1e-8):
        raise ArithmeticError("nuisance nesting violation")
    prob = selective(d)[1]
    c80 = selective(d, .8)[1]
    lo, hi = selective(jw)[1], selective(jg)[1]
    slo, shi = selective(jw, .8)[1], selective(jg, .8)[1]
    return dict(depth_m=depth, d_known=d, known_p=prob, known_m=depth*prob,
                c80_p=c80, c80_m=c80*depth, c50_p=selective(d, .50)[1],
                offset_p=selective(off)[1], gain_p=selective(gain)[1],
                affine_p=selective(affine)[1],
                shift_lb_p=selective(sw)[1], shift_ub_p=selective(sg)[1],
                d_witness=jw, d_separator=jg,
                joint_lb_p=lo, joint_ub_p=hi, joint_lb_m=lo*depth, joint_ub_m=hi*depth,
                joint_c80_lb_p=slo, joint_c80_ub_p=shi,
                joint_c80_lb_m=slo*depth, joint_c80_ub_m=shi*depth)


def table(rows):
    stream = io.StringIO()
    out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow({k: f"{v:.9g}" if isinstance(v, (float, np.floating)) else v
                      for k, v in row.items()})
    return stream.getvalue()


def evaluate(root):
    fingerprint = hashes(root)
    cfg, oracle, scene = load_reference(root)
    sigma = cfg["noise_sd"]
    ref_rows, stats = oracle.run(cfg)
    ref = {(r["seed"], r["diameter_m"], r["half_angle_deg"]): r for r in ref_rows}
    errors = dict(template_abs=0., separation_abs=0., depth_abs_m=0., probability_abs=0.,
                  mae_abs_m=0., median_abs=0., median_abs_m=0.)
    records = []
    seeds = [int(s.split("-")[1]) for s in cfg["roles"]["evaluation"]]
    if len(set(seeds)) != len(seeds) or set(cfg["roles"]["evaluation"]) & set(cfg["roles"]["development"]):
        raise ValueError("unexpected evaluation split")
    raw = {}
    for seed in seeds:
        for diameter in cfg["diameter_m"]:
            own = Reconstruction(cfg, seed, diameter)
            patch = scene.Patch.make(cfg, seed, diameter)
            depth = own.depth()
            for a in cfg["half_angles_deg"]:
                p, m = own.pair(a)
                r = ref[seed, diameter, a]
                for kind, image in (("P", p), ("M", m)):
                    diff = np.max(abs(image - patch.image_stack(kind, [-a, a])))
                    errors["template_abs"] = max(errors["template_abs"], float(diff))
                if a == 0 and not np.array_equal(p, m):
                    raise AssertionError("independent nadir mismatch")
                values = risks(p, m, sigma, depth)
                for our, their, err in (("depth_m", "measured_depth_m", "depth_abs_m"),
                                        ("d_known", "separation", "separation_abs"),
                                        ("known_p", "optimal_error", "probability_abs"),
                                        ("known_m", "mae_floor_m", "mae_abs_m")):
                    errors[err] = max(errors[err], abs(float(values[our] - r[their])))
                if (seed, diameter, a) == (17, 16, 1):
                    raw = dict(seed=seed, diameter_m=diameter, half_angle_deg=a,
                               trials_per_class=2048, errors_PM=full_raster(p, m, sigma),
                               predicted_p=round(values["known_p"], 9))
                records.append(dict(texture=seed, diameter_m=diameter, half_angle_deg=a, **values))
    groups = []
    for summary in stats["curve"]:
        dm, ang = summary["diameter_m"], summary["half_angle_deg"]
        subset = [r for r in records if (r["diameter_m"], r["half_angle_deg"]) == (dm, ang)]
        if len(subset) != len(seeds) or summary["n"] != len(subset):
            raise AssertionError("incorrect group size")
        med = {k: float(np.median([r[k] for r in subset])) for k in ("known_p", "known_m")}
        for key, field, name in (("known_p", "median_error", "median_abs"),
                                 ("known_m", "median_lower_bound_m", "median_abs_m")):
            errors[name] = max(errors[name], abs(med[key]-summary[field]))
        avg = {k: float(np.mean([r[k] for r in subset]))
               for k in values if k.endswith(("_p", "_m"))}
        d = [r["d_known"] for r in subset]
        h = [r["depth_m"] for r in subset]
        groups.append(dict(diameter_m=dm, half_angle_deg=ang, n=len(seeds),
                           median_known_p=med["known_p"], median_known_m=med["known_m"], **avg,
                           pooled80_p=pooled(d, np.ones(len(d)), .8), pooled80_m=pooled(d, h, .8)))
    if len(records) != len(ref) or len(ref) != 192 or len(groups) != 24:
        raise AssertionError("unexpected E000 v1 dimensions")
    if not np.isfinite([list(r.values()) for r in records]).all() or max(errors.values()) > 1e-8:
        raise ArithmeticError(errors)
    if hashes(root) != fingerprint:
        raise RuntimeError("source changed during audit")
    report = dict(sha256=fingerprint, pair_count=len(records), group_count=len(groups),
                  max_differences={k: float(f"{v:.5g}") for k, v in errors.items()},
                  oracle_nadir_gap=stats["nadir_max_abs"], oracle_mc_gap=stats["max_mc_gap"],
                  gains=GAINS, horizontal_px=SHIFT_PX, full_raster=raw,
                  largest_joint_p_width=round(max(r["joint_ub_p"]-r["joint_lb_p"] for r in records), 10),
                  largest_shift_p_width=round(max(r["shift_ub_p"]-r["shift_lb_p"] for r in records), 10))
    return {"pairs.csv": table(records), "groups.csv": table(groups),
            "verification.json": json.dumps(report, indent=2, sort_keys=True)+"\n"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=HERE.parents[1],
                        help="root containing 05_算法代码 and 06_实验与结果")
    parser.add_argument("--write", action="store_true", help="regenerate local audit artifacts")
    args = parser.parse_args()
    start = perf_counter()
    for name, contents in evaluate(args.repo.resolve()).items():
        path = HERE/name
        if args.write:
            path.write_text(contents, encoding="utf-8", newline="\n")
        elif path.read_text(encoding="utf-8") != contents:
            raise SystemExit(f"check differences before refreshing: {name}")
        print("wrote" if args.write else "verified", name)
    print(f"{perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()
