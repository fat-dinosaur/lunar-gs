"""Read-only behavior probes for E000 v1, separate from the independent audit."""

import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

from audit_e000 import inputs, LIB


def accepts(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return False
    return True


def probe(root):
    cfg, rows, _, _ = inputs(root)
    # Execute only the two named source files. No package or CLI initialization.
    patch = runpy.run_path(str(root / LIB / "scene.py"))["Patch"]
    records = runpy.run_path(str(root / LIB / "records.py"))
    split = {"development": ["texture-17"], "evaluation": ["texture-017"]}
    tiny = min(r["optimal_error"] for r in rows)
    result = dict(
        accepted_alias=accepts(records["check_roles"], split),
        parsed_seeds=[int(x[0].split("-")[1]) for x in split.values()],
        accepts_zero_for_tail=accepts(records["close_tree"], tiny, 0.0),
        tail=tiny,
    )
    cases = []
    for label in cfg["roles"]["evaluation"]:
        seed = int(label.split("-")[1])
        scene = patch.make(cfg, seed, 4)
        ref = scene.ground()
        floor = np.flatnonzero(scene.regions()[1])
        if floor.size != 4:
            continue
        a, b = ref.copy(), ref.copy()
        vals = ref.ravel()[floor]
        a.flat[floor[vals.argmin()]] = np.nan
        b.flat[floor[vals.argmax()]] = np.nan
        common = np.where(np.isfinite(a) & np.isfinite(b), ref, np.nan)
        cases.append(dict(seed=seed, own_a=scene.measure(a), own_b=scene.measure(b),
                          truth=scene.measure(ref),
                          common_undefined=math.isnan(scene.measure(common))))
    result["missing_floor"] = cases

    scene = patch.make(cfg, 17, 4)
    p, m = (scene.render(kind, 0) for kind in ("P", "M"))
    result["nadir_unequal_float64"] = int(np.count_nonzero(p != m))
    result["nadir_unequal_float32"] = int(np.count_nonzero(p.astype("f4") != m.astype("f4")))
    angles = [-8, 8]
    p, m = (scene.image_stack(kind, angles) for kind in ("P", "M"))
    a, b = (scene.image_stack(kind, angles, noise_sd=cfg["noise_sd"]) for kind in ("P", "M"))
    c = scene.image_stack("M", angles, noise_sd=cfg["noise_sd"], noise_seed=1)
    result["noise_residual_sd"] = {
        "same_default": float(np.std((a-p) - (b-m))),
        "independent_seeds": float(np.std((a-p) - (c-m))),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(json.dumps(probe(parser.parse_args().root.resolve()), indent=2, allow_nan=False))
