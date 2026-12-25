"""Emit the complete E003 development fixture to stdout. No blind inputs."""
from hashlib import sha256
import json
import platform

import numpy as np
import scipy

from lunargs.terrain import Sensor, Terrain


def digest(*arrays):
    """SHA-256 over ordered, C-contiguous little-endian float64 arrays."""
    h = sha256()
    for a in arrays:
        h.update(np.asarray(a, dtype="<f8").tobytes(order="C"))
    return h.hexdigest()


def example(seed, diameter):
    if seed not in (3, 9) or diameter not in (8, 12):
        raise ValueError("development examples only")
    t = Terrain.make(seed, diameter)
    ref = [t.ground(k) for k in "PMF"]
    stacks = [t.observe(k, [0, -16, 16], noise_seed=seed) for k in "PMF"]
    (p, pn), (m, mn), (f, _) = stacks
    if not (np.array_equal(p[0], m[0]) and np.array_equal(pn[0], mn[0])):
        raise RuntimeError("static nadir mismatch")
    if not np.array_equal(ref[1], ref[2]):
        raise RuntimeError("mismatched control geometry")
    drift = [t.observe(k, [0], sun_offsets_deg=[(-4., 12.)])[0] for k in "PM"]
    refined = t.observe("P", [-16], sensor=Sensor(subpixels=6))[0][0]
    return {
        "seed": seed, "diameter_m": diameter, "center_xy_m": t.center,
        "rim_floor_counts": [int(mask.sum()) for mask in t.regions()],
        "contrast_PMF_m": [t.measure(h) for h in ref],
        "contrast_injection_m": t.measure(t.crater),
        "nadir_PM_max": float(np.max(abs(p[0] - m[0]))),
        "nadir_MF_max": float(np.max(abs(m[0] - f[0]))),
        "stereo_PM_max": float(np.max(abs(p[1:] - m[1:]))),
        "drift_nadir_PM_max": float(np.max(abs(drift[0] - drift[1]))),
        "subpixel_refinement_rms": float(np.sqrt(np.mean((p[1] - refined)**2))),
        "reference_sha256": digest(*ref),
        "static_stacks_sha256": digest(*(a for pair in stacks for a in pair)),
    }


if __name__ == "__main__":
    print(json.dumps({
        "development_only": True,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "examples": [example(seed, d) for seed in (3, 9) for d in (8, 12)],
    }, indent=2, allow_nan=False))
