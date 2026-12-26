"""Score only complete sets of opened synthetic predictions against artificial surfaces."""
import csv
from pathlib import Path
import sys
import numpy as np

from dev_grid import DEV, OUT
from geometry import ROOT

sys.path.insert(0, str(ROOT / "04_月球数据/laser_support"))
from laser_support import Grid, Plan  # noqa: E402

METHODS = ["plane", "raw", "stereo", "prior", "gs", "corrected", "reverse"]


def evaluate(dev, a, t, mask, mask_name):
    truth = t["height_m"]
    plan = Plan(Grid(len(truth), float(t["lon_E"]), float(t["lat_N"])))
    bag = [a[name] for name in METHODS]+[truth]
    valid = mask & np.isfinite(bag).all(axis=0)
    preds = [plan.apply(z, valid) for z in bag]
    ref = preds[-1]
    b = a["artifact"][valid]
    eg = (a["gs"]-truth)[valid]
    mse_g = np.mean(eg**2)
    self_cost = np.mean(b*b)
    cross = 2*np.mean(eg*b)
    for method, chart, p in zip(METHODS, bag, preds):
        e = (chart-truth)[valid]
        mse = np.mean(e*e)
        if method in ("corrected", "reverse"):
            sign = 1. if method == "reverse" else -1.
            np.testing.assert_allclose(mse-mse_g, self_cost+sign*cross, atol=2.e-11)
        if not p["ok"][0] or not ref["ok"][0]:
            raise ValueError("incomplete 40 m development support")
        disc = p["disc_m"][0]-ref["disc_m"][0]
        yield dict(dev=dev, mask=mask_name, method=method, n=int(valid.sum()), controls=int(
            (a["control_usable"] & valid).sum()), mae_m=np.mean(abs(e)), mse_m2=mse, rmse_m=np.sqrt(mse),
            q95_abs_m=np.quantile(abs(e), .95), max_abs_m=np.max(abs(e)),
            center_error_m=p["center_m"][0, 0]-ref["center_m"][0, 0],
            disc40_error_m=disc[0], disc40_nine_mae_m=np.mean(np.abs(disc)),
            gaussian40_error_m=p["gaussian_m"][0, 0]-ref["gaussian_m"][0, 0],
            amplitude_m=p["plane"]["amplitude_m"], true_amplitude_m=ref["plane"]["amplitude_m"],
            variance_error_m2=np.var(e), mean_error_m=np.mean(e),
            control_variance_m2=np.var(b), control_power_m2=self_cost,
            twice_product_m2=cross, delta_mse_vs_gs_m2=mse-mse_g)


def run():
    for name in ("1", "2", "3"):
        (OUT/(name+".npz")).stat()
    rows = []
    for name in ("1", "2", "3"):
        with np.load(DEV/name/"truth.npz", allow_pickle=False) as t, np.load(
                OUT/(name+".npz"), allow_pickle=False) as a:
            valid = a["gs_usable"] & a["prior_usable"] & np.isfinite(a["stereo"])
            for mask_name, mask in [("base", valid), ("intersection", valid & a["control_usable"])]:
                rows.extend(evaluate(name, a, t, mask, mask_name))
    with (OUT/"metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
            if row["mask"] == "base" and row["method"] in ("gs", "corrected", "reverse"):
                print(row["dev"], row["method"], row["controls"], [
                    round(row[k], 7) for k in ("mae_m", "mse_m2", "disc40_error_m",
                                               "control_power_m2", "twice_product_m2")])


if __name__ == "__main__":
    run()
