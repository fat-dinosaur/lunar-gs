"""Two known templates with independent Gaussian detector noise."""
import math

import numpy as np
from scipy.special import ndtr

from .scene import Patch


def separation(positive, mimic, sigma):
    if sigma <= 0 or positive.shape != mimic.shape or not np.all(np.isfinite(positive - mimic)):
        raise ValueError("invalid pair or noise scale")
    return math.sqrt(float(np.sum(np.square(positive - mimic, dtype=np.float64)))) / sigma


def binary_error(distance):
    if distance < 0 or not math.isfinite(distance):
        raise ValueError("distance must be finite and nonnegative")
    return float(ndtr(-distance / 2))


def trial(cfg, seed, diameter, angle):
    p = Patch.make(cfg, seed, diameter)
    a = p.image_stack("P", [-angle, angle])
    b = p.image_stack("M", [-angle, angle])
    delta = separation(a, b, cfg["noise_sd"])
    prob = binary_error(delta)
    d = p.measure(p.ground())
    # Monte Carlo in the 1-D sufficient statistic. A separate full-raster
    # test checks this reduction. No inference algorithm sees these templates.
    ids = [seed, int(round(diameter*100)), int(round(1000*angle)), 1729]
    rng = np.random.default_rng(np.random.SeedSequence(ids))
    sim = np.mean(rng.standard_normal(cfg["n_monte_carlo"]) < -0.5*delta)
    return dict(seed=seed, diameter_m=diameter, half_angle_deg=angle,
                measured_depth_m=d, separation=delta, optimal_error=prob,
                mae_floor_m=prob*abs(d), monte_carlo_error=float(sim),
                max_radiance_gap=float(np.max(np.abs(a-b))))


def run(cfg):
    rows = []
    for scene in cfg["roles"]["evaluation"]:
        seed = int(scene.split("-")[1])
        for diameter in cfg["diameter_m"]:
            for angle in cfg["half_angles_deg"]:
                rows.append(trial(cfg, seed, diameter, angle))
    zero = [r for r in rows if r["half_angle_deg"] == 0]
    if not zero or max(r["max_radiance_gap"] for r in zero) > 1.e-12:
        raise AssertionError("non-identical nadir pair")
    table = []
    for d in cfg["diameter_m"]:
        for a in cfg["half_angles_deg"]:
            group = [r for r in rows if r["diameter_m"] == d and r["half_angle_deg"] == a]
            table.append(dict(diameter_m=d, half_angle_deg=a,
                              median_error=float(np.median([r["optimal_error"] for r in group])),
                              median_lower_bound_m=float(np.median([r["mae_floor_m"] for r in group])),
                              n=len(group)))
    return rows, dict(n=len(rows), nadir_max_abs=max(r["max_radiance_gap"] for r in zero),
                      max_mc_gap=max(abs(r["optimal_error"]-r["monte_carlo_error"]) for r in rows),
                      curve=table)
