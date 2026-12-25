"""Only for the three opened development phantoms. Predictions saved before scoring."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np

from geometry import build, orbit, ROOT
from strips import artificial
from directions import axes, evidence, ranking, reduce

DEV = ROOT / "local/lalt_sim/dev"
OUT = ROOT / "local/wide_stereo/bootstrap"
MODES = ("intensity", "balanced")
CONFIGS = ((False, 11), (True, 11), (False, 18))


def run(idx):
    lon, lat, strips = artificial(DEV / str(idx) / "image.npz")
    out = OUT / str(idx)
    out.mkdir(parents=True, exist_ok=True)
    layers = [s.filtered(1.8, 6.) for s in strips]
    with orbit.pair() as cams:
        views = build(cams, lon, lat)
        for dense, half in CONFIGS:
            stamp = time.perf_counter()
            h, b = axes(dense)
            c = evidence(views, layers, h, b, 8., half)
            name = f"{int(dense)}_{half}"
            np.save(out / (name+".npy"), c, allow_pickle=False)
            for mode in MODES:
                result = ranking(views, strips, c, h, b, mode)
                (out / f"{name}_{mode}.json").write_text(
                    json.dumps(result, indent=2, allow_nan=False)+"\n", "utf-8", newline="\n")
                print(idx, name, mode, result["status"], result["refined"][:1],
                      round(time.perf_counter()-stamp, 3), flush=True)


def summarize():
    # Fail closed if any input is absent.
    for i in (1, 2, 3):
        for dense, half in CONFIGS:
            for mode in MODES:
                (OUT / str(i) / f"{int(dense)}_{half}_{mode}.json").stat()
    rows = []
    for idx in (1, 2, 3):
        out = OUT / str(idx)
        with np.load(DEV / str(idx) / "truth.npz", allow_pickle=False) as data:
            z = float(data["height_m"][48, 48])
            y = float(data["row_bias_px"])
        for dense, half in CONFIGS:
            h, b = axes(dense)
            name = f"{int(dense)}_{half}"
            scores = np.load(out/(name+".npy"), allow_pickle=False)
            for mode in MODES:
                c = reduce(scores, mode)
                within = (np.abs(h[:, None]-z) <= 40.) & (np.abs(b[None, :]-y) <= 4.)
                rank = 1+np.sum(c > c[within].max()) if np.isfinite(c[within]).any() else ""
                pred = json.loads((out/f"{name}_{mode}.json").read_text("utf-8"))
                best = pred["refined"][0] if pred["refined"] else None
                near = [j+1 for j, p in enumerate(pred["coarse"])
                        if abs(p["height_m"]-z) <= 40. and abs(p["bias_px"]-y) <= 4.]
                rows.append(dict(dev=idx, spacing_m=8 if dense else 16, width_m=16*half, mode=mode,
                                 valid_hypotheses=pred["n_evaluated"], in_box_rank=rank,
                                 first_usable_coarse=near[0] if near else "",
                                 closest_height_m=min((abs(p["height_m"]-z) for p in pred["refined"]),
                                                      default=""),
                                 top_delta_z_m=best["height_m"]-z if best else "",
                                 top_delta_line_px=best["bias_px"]-y if best else "",
                                 score=best["score"] if best else "", gap=pred.get("gap", ""),
                                 status=pred["status"]))
    with (OUT/"summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: format(v, ".10g") if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", choices=["1", "2", "3", "score"])
    a = p.parse_args()
    if a.index == "score":
        summarize()
    else:
        run(int(a.index))
