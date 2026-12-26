"""Replay only the four already published E025 development groups and artificial controls."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import sys

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
          "OMP_THREAD_LIMIT", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT/"04_月球数据"), str(ROOT/"05_算法代码")]
import numpy as np

from guarded_detail import predict
from guarded_detail.operators import metrics
from relief_fission import generate
from shape import summarise

LOG = HERE.parents[1]/"replication"/"E025"/"development.csv"
# Git 7e78316, relief_fission/verify.py. No alternate seeds or group arguments.
EXPECTED = (
    "ccbf072374cec236a0207d2a22bf040a451cfeec1949fa327e3c20fb7821e507",
    "258ad1ae1eaf89dbc234892534e1d6cbec18c0c6583c9ee2634f53eb9c344745",
    "52dfdd17e80d70717b6daaa8d86a5950e1eb288eb36291cb887f080ae9456106",
    "b3c97e27038ff7e280e2bfdba509e14af75d552b94567d9f21f4f8b3ee8eadfb",
)
FAMILIES = ("smooth", "crater", "rim", "rough")
REGIMES = ("nominal", "stress")
CUT = 1.e-8


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def freeze_development():
    """Only a fixed offline development replay. No custody path, seed or data arguments."""
    scenes = []
    for group in range(4):
        batch = generate(bytes(range(32)), group)
        require([(d["family"], d["regime"]) for d in batch] ==
                [(f, r) for f in FAMILIES for r in REGIMES], "development identity")
        digest = sha256(b"".join(d[k].tobytes("C") for d in batch for k in ("x", "y", "zeta")))
        require(digest.hexdigest() == EXPECTED[group], "development bytes changed")
        scenes.extend(batch)
    fixed = []
    for d in scenes:
        out, _ = predict(d["y"].copy(), d["zeta"].copy())
        for a in out.values():
            require(a.shape == (65, 65) and np.isfinite(a).all(), "prediction")
            a.flags.writeable = False
        fixed.append(out)
    return scenes, fixed


def check_log(scenes, fixed):
    methods = list(fixed[0])
    require(len(methods) == 14 and all(list(o) == methods for o in fixed), "methods")
    old = np.array([metrics(np.stack(list(o.values())) - d["x"])
                    for o, d in zip(fixed, scenes, strict=True)])
    with LOG.open(encoding="utf-8-sig", newline="") as file:
        log = list(csv.DictReader(file))
    require([(r["regime"], r["method"]) for r in log] ==
            [(r, m) for r in REGIMES for m in methods], "logged methods")
    j = methods.index("plane")
    for row in log:
        use = [s["regime"] == row["regime"] for s in scenes]
        v = old[use, methods.index(row["method"])]
        diff = (old[use, j] - v).min(axis=1)
        signs = "".join("+" if a > CUT else "-" if a < -CUT else "." for a in diff)
        original = np.array([float(row[k]) for k in ("height_mse_m2", "disc_mse_m2")])
        require(np.array_equal(np.round(v.mean(axis=0), 4), original) and signs == row["by_scene"]
                and signs.count("+") == int(row["both_lower"])
                and signs.count("-") == int(row["either_higher"]), "development log mismatch")
    return methods, old


def posterior(scenes, fixed, methods, old):
    scores = np.empty((len(scenes), len(methods), 5))
    for i, (d, out) in enumerate(zip(scenes, fixed, strict=True)):
        for j, name in enumerate(methods):
            m = summarise(d["x"], out[name])
            a, b = m["truth_detail_rms_m"], m["aligned_detail_m"]
            c, r = m["unmatched_rms_m"], m["detail_rmse_m"]
            scores[i, j] = a, b, (b-a)**2, c*c, r*r
    require(np.all(scores[:, :, :1] == scores[:, :1, :1]), "truth changed by method")
    require(np.max(np.abs(scores[..., 2]+scores[..., 3]-scores[..., 4])) < 1e-12, "energy identity")
    require(np.max(scores[..., 4]-old[..., 0]) < 1e-12, "energy exceeds global loss")
    base = methods.index("plane")
    for regime in REGIMES:
        for family in (*FAMILIES, "all"):
            use = [d["regime"] == regime and (family == "all" or d["family"] == family) for d in scenes]
            require(sum(use) == (16 if family == "all" else 4), "group support")
            for j, method in enumerate(methods):
                both = ((old[use, base] - old[use, j]).min(axis=1) > CUT)
                val = scores[use, j]
                a, b, aa, cc, rr = val.mean(axis=0)
                da, dc, dr = (val[:, 2:]-scores[use, base, 2:]).T
                row = dict(regime=regime, family=family, method=method, n=sum(use),
                           mean_truth_m=a, mean_aligned_m=b, amplitude_mse_m2=aa,
                           unmatched_mse_m2=cc, detail_mse_m2=rr)
                for key, delta in (("amplitude", da), ("unmatched", dc), ("detail", dr)):
                    row[f"delta_{key}_m2"] = delta.mean()
                    row[key+"_lower"] = int((delta < -CUT).sum())
                    row[key+"_higher"] = int((delta > CUT).sum())
                yield dict(row, original_both_lower=int(both.sum()),
                           detail_lower_amplitude_higher=int(((dr < -CUT) & (da > CUT)).sum()),
                           both_lower_detail_higher=int((both & (dr > CUT)).sum()),
                           both_lower_amplitude_higher=int((both & (da > CUT)).sum()),
                           three_lower_amplitude_higher=int((both & (dr < -CUT) & (da > CUT)).sum()))


def controls():
    south, east = (np.indices((65, 65), dtype=float)-32)*1.5
    x = np.cos(2*np.pi*east/9.)
    z = np.sin(2*np.pi*south/10.5)
    plane = 2.3 + .21*east - .17*south
    y = x + 2*z
    # Extra check after observing sensitivity to a one-cell shift. Period exactly 4 columns.
    h = np.array([1., 0., -1., 0.])[np.arange(-32, 33) % 4] + 0*south
    broad = 2*np.cos(2*np.pi*south/96.)
    cases = [("exact", x, x), ("half", x, .5*x), ("overshoot", x, 1.5*x), ("reverse", x, -x),
             ("flat_prediction", x, 0*x), ("flat_truth", 0*x, z), ("both_flat", 0*x, 0*x),
             ("orthogonal_plus", x, y), ("orthogonal_minus", x, x-2*z),
             ("halve_observation", x, .5*y), ("opposite_phase", x, -x+2*z),
             ("one_cell_shift", np.cos(2*np.pi*east/6.), np.cos(2*np.pi*(east-1.5)/6.)),
             ("period4_observation", h, h+broad), ("period4_flattened", h, 0*h)]
    rows = {}
    for label, truth, estimate in cases:
        pred = estimate+plane
        h, d = metrics(pred-truth)
        score = summarise(truth, pred)
        amp = (score["aligned_detail_m"]-score["truth_detail_rms_m"])**2
        rows[label] = dict(case=label, **score, amplitude_mse_m2=amp, height_mse_m2=h, disc_mse_m2=d)
    before, after = rows["orthogonal_plus"], rows["halve_observation"]
    require(all(after[k] < before[k] for k in ("height_mse_m2", "disc_mse_m2", "detail_rmse_m"))
            and after["amplitude_mse_m2"] > before["amplitude_mse_m2"]+CUT, "shrinkage counterexample")
    before, after = rows["period4_observation"], rows["period4_flattened"]
    require(after["disc_mse_m2"] < 1.e-24 and after["detail_rmse_m"] > before["detail_rmse_m"]
            and all(after[k] < before[k] for k in ("height_mse_m2", "disc_mse_m2")), "period-4 null")
    return list(rows.values())


def table(rows):
    stream = StringIO()
    w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k: ("0" if abs(v) < 1.e-14 else format(v, ".11g"))
                    if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
    return stream.getvalue().encode("utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit", action="store_true", help="create both new tables once")
    args = ap.parse_args()
    toys = controls()
    scenes, fixed = freeze_development()
    methods, old = check_log(scenes, fixed)
    rows = list(posterior(scenes, fixed, methods, old))
    print("4 group digests, 28 log rows, 32 scenes x 14 methods verified")
    results = {"controls.csv": table(toys), "development.csv": table(rows)}
    if args.emit:
        require(not any((HERE/f).exists() for f in results), "outputs exist")
    for name, data in results.items():
        target = HERE/name
        if args.emit:
            with target.open("xb") as stream:
                stream.write(data)
        else:
            require(target.read_bytes().replace(b"\r\n", b"\n") == data, name)
        print(name, sha256(data).hexdigest())


if __name__ == "__main__":
    main()
