"""Score fixed conditions only after the measurement seal exists."""
import argparse
import csv
import json

from stimuli import HERE, DIRS, PERIODS, np
from stress import csv_bytes, json_bytes, verify


def read(name="measurements.csv"):
    with (HERE/name).open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def mm(row, metric="sd_m"):
    return float(row[metric])*1000


def triple(seq):
    v = np.asarray(list(seq), dtype=float)
    return [float(x) for x in (np.min(v), np.median(v), np.max(v))] if v.size else [None]*3


def complete(row):
    return int(row["core_usable"]) == int(row["core_valid"]) == 576


def subset(rows, **condition):
    return [r for r in rows if all(r[k] == str(v) for k, v in condition.items())]


def single(rows, **condition):
    r, = subset(rows, **condition)
    return r


def decision(rows):
    axes = {}
    for axis in DIRS:
        phases = []
        for j in range(4):
            f, reg = (single(rows, family=k, axis=axis, phase=j) for k in ("main", "regularizer"))
            limit = max(1., 10*mm(reg))
            ok = (complete(f) and complete(reg) and float(f["analytic_err"]) < 1.e-12
                  and f["input_sha256"] == reg["input_sha256"] and mm(f) > limit)
            phases.append(dict(phase=j, original=f["id"], pure=reg["id"], sd_mm=mm(f),
                               limit_mm=limit, passed=ok))
        n = sum(x["passed"] for x in phases)
        axes[axis] = dict(n=n, passed=n >= 3, phases=phases)
    return dict(primary=all(r["passed"] for r in axes.values()), axes=axes)


def summary():
    verify()
    rows, pairs, fd = read(), read("pairs.csv"), read("derivatives.csv")
    f = subset(rows, family="main")
    ctrls = subset(rows, family="replica")
    ok = all(float(r["minus_main_full_max_m"]) < 1.e-5 for r in ctrls)
    out = dict(decision=decision(rows), replica_valid=ok,
               replica_max_diff_m=max(float(r["minus_main_full_max_m"]) for r in ctrls),
               counts=dict(total=len(rows), incomplete=sum(not complete(r) for r in rows)),
               primary_max_err=max(float(r["analytic_err"]) for r in f),
               rotation_rms_mm=triple(mm(r, "rot90_minus_H_rms_m") for r in f if r["axis"] == "V"))
    out["center_mm"] = {k: triple(mm(r, k) for r in f)
                        for k in ("center2_rmse_m", "mean_m", "rmse_m", "sd_m", "sd16_m", "sd32_m",
                                  "sd40_m", "full_valid_sd_m", "max_abs_m")}
    out["comparisons_mm"] = {}
    for family in ("main", "regularizer", "mass", "large", "mask", "sharp", "band", "normalized"):
        group = subset(rows, family=family)
        valid = [r for r in group if complete(r)]
        out["comparisons_mm"][family] = dict(n=len(group), covered=len(valid),
            above_1mm=sum(mm(r) > 1. for r in valid), sd=triple(mm(r) for r in valid),
            diff_from_main_rms=triple(mm(r, "minus_main_rmse_m") for r in valid))
    out["alterations"] = {}
    for family, field in (("amplitude", "amplitude"), ("gain", "gain"), ("iterations", "steps"),
                          ("tilt", "tilt"), ("rate", "scale")):
        g = subset(rows, family=family)
        out["alterations"][family] = []
        for v in sorted({r[field] for r in g}, key=float):
            group = [r for r in g if r[field] == v and complete(r)]
            out["alterations"][family].append(dict(value=float(v), covered=len(group),
                sd_mm=triple(mm(r) for r in group), diff_from_main_rms_mm=triple(
                    mm(r, "minus_main_rmse_m") for r in group)))
    out["derivatives"] = {}
    for mode in ("forward", "depth_only", "mass"):
        group = subset(fd, mode=mode, eps_m=.0001)
        out["derivatives"][mode] = {k: triple(float(r[k]) for r in group) for k in
            ("rms_shared_per_m", "rms_opposite_per_m", "derivative_half_mse_per_m")}
    out["weak"] = []
    for family, signal in [("weak", a) for a in (0., .02, .1, .3, 1.)]+[("along_only", 1.)]:
        group = subset(pairs, family=family, signal=signal)
        out["weak"].append(dict(family=family, ratio=signal, odd_gain=triple(float(r["odd_gain"]) for r in group),
            **{k+"m": triple(mm(r, k) for r in group) for k in
               ("flat_sd_m", "even_sd_m", "odd_mean_m", "odd_sd_m", "plus_rmse_m", "minus_rmse_m")}))
    freqs = []
    for period in PERIODS:
        g = subset(rows, family="period", period=period)
        valid = [r for r in g if complete(r)]
        lo, mid, high = triple(mm(r) for r in valid)
        freqs.append(dict(period_px=period, cycles_per_px=1/period, n=len(g), complete=len(valid),
            above_1mm=sum(mm(r) > 1. for r in valid), min_sd_mm=lo, median_sd_mm=mid, max_sd_mm=high,
            **{f"{d}_median_mm": triple(mm(r) for r in valid if r["axis"] == d)[1] for d in DIRS}))
    return {"summary.json": json_bytes(out), "frequency.csv": csv_bytes(freqs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    for name, blob in summary().items():
        if args.create:
            with (HERE/name).open("xb") as f:
                f.write(blob)
        elif (HERE/name).read_bytes() != blob:
            raise ValueError(name)
    print("Summary", "created" if args.create else "verified")
