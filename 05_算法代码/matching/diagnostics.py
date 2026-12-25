"""Analytic stress cases and interpolation diagnostics, after method freeze."""
import argparse
import json

import numpy as np
from scipy.ndimage import map_coordinates

from development import csv_text, matching, save, sweep

GSD = 0.5
WIDE = [-16, 16]
NARROW = [-4, 4]
FOUR = [-16, -6, 6, 16]
SEARCH = {"max_abs_m": 3, "increment_m": 0.1, "window": 5}


def noise_response():
    """Expected energy on iid unit-variance noise along the detector row.

    Averaging two phase costs averages their energies, not the samples.
    Ignore image boundaries by placing the interpolation near the centre.
    """
    u = 31.0 + np.arange(1024)/1024
    impulse = np.eye(64)
    linear = (u-31)**2 + (32-u)**2
    cubic = sum(map_coordinates(row, [u], order=3, mode="mirror")**2 for row in impulse)

    def response(shift):
        values = matching._resample(impulse, (u+shift)[None])
        return np.sum(values[0]**2, axis=0)

    cases = {"linear": linear, "cubic": cubic, "gaussian_centre": response(0)}
    for angle in (4, 16):
        offset = 0.25*np.cos(np.deg2rad(angle))
        cases[f"gaussian_pair_{angle}deg"] = 0.5*(response(-offset)+response(offset))
    return {k: dict(minimum=v.min(), maximum=v.max(), mean=v.mean(),
                    relative_range=np.ptp(v)/v.mean()) for k, v in cases.items()}


def synthetic(angles, z, *, slope=0.0, contrast=1.0, sd=0.0, shift=0.0,
              change="clean", seed=3):
    """Intersect an analytic inclined plane, then sample a continuous texture."""
    y, u = np.indices((40, 64), dtype=float)
    u -= 31.5
    a = np.deg2rad(angles)[:, None, None]
    offset = np.zeros_like(a)
    offset[-1] = shift
    x = (u+offset + np.sin(a)*z/GSD) / (np.cos(a) - slope*np.sin(a))
    frames = contrast * (np.sin(0.71*x + 0.29*y) + 0.7*np.cos(0.93*x - 0.17*y)
                         + 0.8*np.cos(0.33*x + 0.65*y))
    rng = np.random.default_rng(seed)
    frames += sd*rng.standard_normal(frames.shape)
    if change == "gain":
        frames[-1] = 2.4*frames[-1] + 1.7
    if change == "impulse":
        corrupt = rng.random(frames.shape) < 0.03
        frames[corrupt] += 30*rng.choice([-1, 1], size=corrupt.sum())
    if change == "occlusion":
        frames[-1, 10:30, 24:40] = rng.standard_normal((20, 16))
    if change == "wrong_view":
        frames[-1] = np.roll(frames[-1], 5, axis=1)
    return frames, z + GSD*slope*u


def trials():
    for seed in (3, 9):
        for i in range(-4, 5):
            # ±0.5 px relative shift, in one-eighth-pixel increments.
            height = i*0.125*GSD/(2*np.sin(np.deg2rad(16)))
            for noise in (0.0, 0.4):
                yield "phase", WIDE, dict(seed=seed, z=height, sd=noise)
    for name, angles, kwargs in [
        ("wide", WIDE, {}), ("narrow", NARROW, {}), ("four", FOUR, {}),
        ("gain", WIDE, dict(change="gain")),
        ("slope", WIDE, dict(slope=0.12)),
        ("weak_25pct", WIDE, dict(contrast=0.25)),
        ("weak_10pct", WIDE, dict(contrast=0.10)),
        ("noise_only", WIDE, dict(contrast=0.0)),
        ("constant", WIDE, dict(contrast=0.0, sd=0.0)),
        ("impulses", WIDE, dict(change="impulse")),
        ("occlusion", WIDE, dict(change="occlusion")),
        ("wrong_view", FOUR, dict(change="wrong_view")),
        ("shift_wide", WIDE, dict(shift=0.35)),
        ("shift_narrow", NARROW, dict(shift=0.35)),
        ("out_of_range", WIDE, dict(z=3.6, sd=0.0)),
        ("no_baseline", [10, 10], {}),
    ]:
        yield name, angles, dict({"z": 0.375, "sd": 0.4, "seed": 3}, **kwargs)


def compare(frames, angles, phase):
    if len(set(angles)) > 1:
        h = sweep.estimate(frames, angles, GSD, SEARCH)
        yield "base", dict(height_m=h, valid=np.isfinite(h), saturated=abs(h) >= 3-1.e-8,
                           confidence=np.full_like(h, np.nan))
    if phase:
        levels = np.linspace(-3, 3, 61)/GSD
        volume = matching._cost(frames, np.deg2rad(angles), levels, offsets=(0.0,))
        yield "centre", matching._reconstruct(volume, levels, GSD, 0.5, 0.5)
    yield "frozen", matching.estimate(frames, angles, GSD)


def measure(name, angles, params):
    frames, ref = synthetic(angles, **params)
    interior = np.zeros_like(ref, dtype=bool)
    interior[8:-8, 8:-8] = True
    for method, result in compare(frames, angles, name == "phase"):
        use = interior & result["valid"]
        error = (result["height_m"]-ref)[use]
        row = dict(case=name, seed=params["seed"], noise_sd=params["sd"],
                   intercept_m=params["z"], method=method, n_target=int(interior.sum()),
                   n_valid=int(use.sum()), bias_m=None, mae_m=None, rmse_m=None,
                   saturated=None, confidence=None, occlusion_mae_m=None)
        if error.size:
            row.update(bias_m=error.mean(), mae_m=abs(error).mean(),
                       rmse_m=np.sqrt((error**2).mean()),
                       saturated=result["saturated"][use].mean())
            if method != "base":
                row["confidence"] = result["confidence"][use].mean()
            if name == "occlusion":
                zone = np.s_[10:30, 24:40]
                zone_error = np.abs(result["height_m"][zone]-ref[zone])
                if np.isfinite(zone_error).any():
                    row["occlusion_mae_m"] = np.nanmean(zone_error)
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="compare without writing")
    verify = parser.parse_args().verify
    save("response.json", json.dumps(noise_response(), indent=2) + "\n", verify)
    rows = [r for trial in trials() for r in measure(*trial)]
    save("analytic.csv", csv_text(rows), verify)
