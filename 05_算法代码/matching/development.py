"""Reproduce development-only comparisons. Never read evaluation observations."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from lunargs import matching, sweep
from lunargs.scene import Patch

CONFIG = HERE.parents[1] / "06_实验与结果/protocols/E001.json"
CANDIDATES = dict(A=(0.5, 0.5), B=(2, 2), C=(8, 8),
                  D=(2, 12), E=(8, 2), F=(24, 8))
VIEWS = ("narrow", "wide", "four", "eight")


def cases(selection):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    if cfg["roles"]["development"] != ["texture-3", "texture-9"]:
        raise RuntimeError("development roles changed")
    if cfg["stereo"] != {"max_abs_m": 3, "increment_m": 0.1, "window": 5}:
        raise RuntimeError("reference search changed")
    for seed in ((3,) if selection else (3, 9)):
        for diameter in cfg["diameter_m"]:
            patch = Patch.make(cfg, seed, diameter)
            for view in (("wide",) if selection else VIEWS):
                angles = cfg["views"][view]
                noise = 10000*seed + 10*int(diameter) + VIEWS.index(view)
                for kind in cfg["kinds"]:
                    images = patch.image_stack(kind, angles, noise_sd=cfg["noise_sd"],
                                               noise_seed=noise).clip(0, 1)
                    meta = dict(seed=seed, diameter_m=diameter, view=view, kind=kind,
                                noise_seed=noise,
                                image_sha256=hashlib.sha256(images.tobytes()).hexdigest())
                    yield images, angles, patch, meta, cfg


def alternatives(images, angles, gsd, selection):
    if not selection:
        yield "frozen", matching.estimate(images, angles, gsd)
        return
    levels = np.linspace(-3, 3, 61)/gsd
    prepared = matching._cost(images, np.deg2rad(angles), levels)
    for name, (slope, bending) in CANDIDATES.items():
        if prepared is None:
            result = matching._empty(images.shape[1:])
        else:
            result = matching._reconstruct(prepared, levels, gsd, slope, bending)
        yield name, result


def mean(values):
    return float(np.mean(values)) if len(values) else float("nan")


def scores(patch, kind, predicted, cfg, baseline):
    mask = np.zeros_like(baseline, bool)
    m = cfg["margin_px"]
    mask[m:-m, m:-m] = True
    use = mask & predicted["valid"] & np.isfinite(baseline)
    truth = patch.ground(kind)
    rim, floor = patch.regions()
    result = dict(n_target=int(mask.sum()), n_common=int(use.sum()),
                  n_candidate=int((mask & predicted["valid"]).sum()),
                  n_base=int((mask & np.isfinite(baseline)).sum()),
                  n_floor=int(floor.sum()), n_rim=int(rim.sum()),
                  n_floor_common=int((floor & use).sum()), n_rim_common=int((rim & use).sum()))
    for key, z in [("true", truth), ("base", baseline), ("new", predicted["height_m"])]:
        result[key+"_depth_m"] = patch.measure(np.where(use, z, np.nan),
                                                cfg["require_region_fraction"])
        if key == "true":
            continue
        err = z[use]-truth[use]
        result[key+"_bias_m"] = mean(err)
        result[key+"_mae_m"] = mean(abs(err))
        result[key+"_rmse_m"] = np.sqrt(mean(err**2))
        result[key+"_depth_ae_m"] = abs(result[key+"_depth_m"]-result["true_depth_m"])
    result["status"] = "ok" if np.isfinite(result["new_depth_m"]) else "low_support"
    result["base_saturated"] = mean(np.abs(baseline[use]) >= 3-1.e-8)
    result["new_saturated"] = mean(predicted["saturated"][use])
    confidence = predicted["confidence"][use]
    result["confidence"] = mean(confidence)
    order = np.argsort(confidence, kind="stable")
    k = len(order)//4
    result["low_quartile_mae_m"] = mean(abs(err[order[:k]]))
    result["high_quartile_mae_m"] = mean(abs(err[order[-k:]])) if k else float("nan")
    return result


def ranking(rows):
    choices = {}
    for name in CANDIDATES:
        data = [r for r in rows if r["method"] == name]
        if (len(data) != 9 or any(r["status"] != "ok" or
                                  r["n_common"] < 0.95*r["n_target"] for r in data)):
            choices[name] = None
            continue
        pits = mean([r["new_depth_ae_m"] for r in data if r["kind"] == "P"])
        flats = mean([abs(r["new_depth_m"]) for r in data if r["kind"] != "P"])
        surfaces = mean([r["new_mae_m"] for r in data])
        choices[name] = dict(weights=CANDIDATES[name], pits=pits, flats=flats,
                             surfaces=surfaces, score=0.5*pits + 0.25*(flats+surfaces))
    ranked = sorted((v["score"], k) for k, v in choices.items() if v)
    return dict(candidates=choices, winner=ranked[0][1] if ranked else None)


def save(name, text, verify):
    path = HERE / name
    if verify:
        if text != path.read_text(encoding="utf-8"):
            raise RuntimeError(f"record differs: {name}")
        print("exact reproduction", name)
    else:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)


def csv_text(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v
                         for k, v in row.items()})
    return out.getvalue()


def run(selection, verify):
    rows = []
    for images, angles, patch, meta, cfg in cases(selection):
        baseline = sweep.estimate(images, angles, patch.gsd, cfg["stereo"])
        for name, result in alternatives(images, angles, patch.gsd, selection):
            measurements = scores(patch, meta["kind"], result, cfg, baseline)
            rows.append(dict(method=name, **meta, **measurements))
    if len(rows) != (54 if selection else 72):
        raise RuntimeError("unexpected development cases")
    save("selection.csv" if selection else "assessment.csv", csv_text(rows), verify)
    if selection:
        text = json.dumps(ranking(rows), indent=2, allow_nan=False) + "\n"
        save("selection.json", text, verify)
        print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["select", "assess"])
    parser.add_argument("--verify", action="store_true", help="compare without writing")
    args = parser.parse_args()
    run(args.phase == "select", args.verify)
