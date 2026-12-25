"""Paired analytic PSF/gain checks on exactly the same ground pixels."""
import csv
import numpy as np
import torch
from study import HERE, ANALYTIC, simulate, solve, sha, mae, write_csv


def compare():
    torch.set_num_threads(1)
    with (HERE / "analytic.csv").open(encoding="utf8") as f:
        source = {row["case"]: row for row in csv.DictReader(f)}
    fits = {}
    shared = np.ones((40, 64), bool)
    for label, angles in ANALYTIC:
        if label not in ("same", "no_gain", "wrong_psf"):
            continue
        images, truth = simulate(angles, .8, 4.8)
        sigmas = .65 if label == "wrong_psf" else (.55, .85)
        fit, _ = solve(images, angles, .8, max_abs_m=8., detector_sigma_px=sigmas,
                       offsets_px=(.35, -.45), noise_sd=.003, balance=(label != "no_gain"),
                       mode="native")
        if (sha(images) != source[label]["image_sha"] or
                sha(fit["height_m"]) != source[label]["output_sha"]):
            raise RuntimeError("analytic replication mismatch")
        fits[label] = fit
        shared &= fit["valid"]
    if not shared.any():
        raise RuntimeError("no common measurements")
    return [dict(case=k, common_n=int(shared.sum()), coverage=shared.mean(),
                 init_mae_m=mae(fit["init_mean_m"], truth, shared),
                 mae_m=mae(fit["mean_m"], truth, shared), mask_sha=sha(shared))
            for k, fit in fits.items()]


if __name__ == "__main__":
    rows = compare()
    dest = HERE / "common.csv"
    if dest.exists():
        with dest.open(encoding="utf8") as f:
            if list(csv.DictReader(f)) != [{k: str(v) for k, v in row.items()} for row in rows]:
                raise RuntimeError("paired measurements differ")
    else:
        write_csv(dest, rows)
    print("Matching observations, predictions and shared support verified.")
