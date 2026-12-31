"""E074 pretest. Read the sealed zer final state only, never reference geometry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "05_算法代码" / "ellipsoid_gs"))
import lift74 as m


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def fingerprint(array):
    out = np.ascontiguousarray(array, dtype="<f4").copy()
    out[np.isnan(out)] = np.float32(np.nan)
    return hashlib.sha256(out.tobytes()).hexdigest()


def summary(x):
    if not x.size:
        return None
    q = np.percentile(x, [0, 50, 90, 99, 100])
    return dict(zip(("min", "p50", "p90", "p99", "max"), q.tolist(), strict=True))


def sealed(folder):
    records = ROOT / "06_实验与结果" / "records" / "E073"
    lock = json.loads((records / "predictions.json").read_text(encoding="utf-8"))["files"]
    files = ("settings.json", "adaptive/final.npz", "adaptive/final_view.npz")
    hashes = {}
    for name in files:
        if sha(folder / name) != lock["zer/"+name]:
            raise ValueError("E073 zer digest mismatch: "+name)
        hashes[name.split("/")[-1]] = lock["zer/"+name]
    camera = json.loads((folder/files[0]).read_text(encoding="utf-8"))["camera"]
    if (camera["height"], camera["width"]) != (385, 1281):
        raise ValueError("unexpected image shape")
    return camera, folder / files[1], folder / files[2], hashes


def raster(view_path, camera, aux, good, maps):
    # Held separate from lift(). This is the terminal renderer's own output,
    # not a reconstruction target, sensor truth, evaluation mask or matching hint.
    with np.load(view_path, allow_pickle=False) as image:
        alpha = image["alpha"].astype(float)
        z = image["z"].astype(float)
    if (alpha.shape != good.shape or z.shape != good.shape or
            not np.isfinite(alpha).all() or not np.isfinite(z).all()):
        raise ValueError("invalid terminal raster")
    visible = (alpha >= .2) & (z > 0)
    cpu = aux["alpha"] >= .2
    match = visible & cpu
    fb = camera["fx"]*camera["base"]
    disp = np.divide(fb, z, out=np.zeros_like(z), where=visible)
    delta_d = np.abs(fb/aux["z"][match]-disp[match])
    delta_a = np.abs(alpha-aux["alpha"])
    # Only a readout diagnostic: never differentiate a covered pixel against a hole.
    use = (good[1:-1, 1:-1] & visible[1:-1, 1:-1]
           & visible[:-2, 1:-1] & visible[2:, 1:-1]
           & visible[1:-1, :-2] & visible[1:-1, 2:])
    grad = np.stack(((disp[1:-1, 2:]-disp[1:-1, :-2])/2,
                     (disp[2:, 1:-1]-disp[:-2, 1:-1])/2), axis=-1)[use]
    return {
        "alpha_abs": summary(delta_a), "alpha_mae": float(delta_a.mean()),
        "common": int(match.sum()), "cpu_only": int((cpu & ~visible).sum()),
        "raster_only": int((visible & ~cpu).sum()),
        "neither": int((~cpu & ~visible).sum()),
        "abs_z_delta_m": summary(abs(z[match]-aux["z"][match])),
        "abs_center_disparity_delta_px": summary(delta_d),
        "finite_difference_common": int(use.sum()),
        "finite_difference_disagreement_px_per_px": {
            k: summary(np.linalg.norm(a[1:-1, 1:-1][use]-grad, axis=1))
            for k, a in maps.items()},
        "readout_check": bool(delta_a.mean() <= .002 and delta_d.size and
                              np.median(delta_d) <= .05),
    }


def audit(folder, repeat=True):
    cam, field, view, hashes = sealed(folder)
    with np.load(field, allow_pickle=False) as f:
        count = len(f["xyz"])
    # First run the exact public API. A separately tiled run checks its output.
    if repeat:
        first = m.lift(field, cam)
        maps, aux = m._lift(field, cam, True, budget=155_000)
        for name, x in first.items():
            np.testing.assert_array_equal(x, maps[name])
    else:
        maps, aux = m.lift_with_diagnostics(field, cam)
    coverage = aux["alpha"] >= m.PARAMETERS["coverage_min"]
    layer = coverage & (aux["share"] >= m.PARAMETERS["layer_share_min"])
    ok = np.isfinite(maps["volume"][..., 0])
    for image in maps.values():
        if image.shape != (*ok.shape, 2) or image.dtype != np.float32:
            raise AssertionError("slope format")
        if not np.isfinite(image[ok]).all() or not np.isnan(image[~ok]).all():
            raise AssertionError("unpaired masks")
    if np.any(ok & ~layer):
        raise AssertionError("inadmissible layer")
    v, a = (maps[k][ok].astype(float) for k in ("volume", "ablation"))
    delta = v-a
    between = aux["between_delta"][ok]
    length = lambda x: np.linalg.norm(x, axis=1)
    shift = 3*length(delta)
    effect = shift >= .01
    return {
        "source": hashes, "parameters": m.PARAMETERS, "field_count": count,
        "python": sys.version.split()[0], "numpy": np.__version__,
        "repeat_equal_other_tiles": True if repeat else None,
        "map_sha256_le_f32": {k: fingerprint(x) for k, x in maps.items()},
        "domain": {"pixels": int(ok.size), "low_alpha": int((~coverage).sum()),
                   "mixed": int((coverage & ~layer).sum()),
                   "degenerate": int((layer & ~ok).sum()),
                   "valid": int(ok.sum()), "valid_fraction": float(ok.mean()),
                   "visible_layer_contributors": summary(aux["components"][ok]),
                   "one_contributor": int((aux["components"][ok] == 1).sum())},
        "gradient_norm_px_per_px": {"volume": summary(length(v)),
                                    "ablation": summary(length(a))},
        "contrast": {
            "max_direction_at_3px": summary(shift), "at_least_0.01px": int(effect.sum()),
            "fraction_valid": float(effect.mean()) if effect.size else None,
            "opposed_vectors": int(((v*a).sum(axis=1) < 0).sum()),
            "between_component_only_at_3px": summary(3*length(between)),
            "within_component_only_at_3px": summary(3*length(delta-between)),
            "between_larger_among_changed": int((effect & (length(between) >
                                                           length(delta-between))).sum()),
            "coverage_and_activity": bool(ok.mean() >= .2 and effect.size and effect.mean() >= .05),
        },
        "raster": raster(view, cam, aux, ok, maps),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zer", type=Path, help="E073 zer directory")
    args = parser.parse_args()
    print(json.dumps(audit(args.zer), allow_nan=False, sort_keys=True, indent=2))
