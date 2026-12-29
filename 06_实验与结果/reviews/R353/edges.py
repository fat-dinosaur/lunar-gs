"""R353. Check E070 end to end and reconstruct horizontal errors from original addresses."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
REC = HERE.parents[1]/"records"
HOME = REC/"E070"
LOCK = "38407a5dd7ea60c1f8a5f318c5ff7abb99cec3f7331645c5fff03116f895b09d"
VIEWS = tuple(f"{s}_{l}" for s in "ABC" for l in ("30", "270"))
NAMES = ("SGBM", "D", "G", "U", "F")
BINS = ("lt5", "5to15", "ge15", "all")
FB = 2073.606492738691 * .30156027102057065
Y = np.r_[480:544, 672:736][:, None]
X = np.arange(800, 1575)[None, :]
CROP = np.s_[408:793, 326:1607]
K = np.array([[2073.606492738691, 0., 640.2096481323242+326],
              [0., 2073.606492738691, 192.082389831543+408], [0., 0., 1.]])


def need(x, tag):
    if not x:
        raise ValueError(tag)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def signed(p, h, keys):
    data = p.read_bytes()
    need(hashlib.sha256(data).hexdigest() == h, p.name)
    with np.load(io.BytesIO(data), allow_pickle=False) as a:
        need(all(a.files.count(k) == 1 for k in keys), "schema")
        return tuple(a[k] for k in keys)


def write(p, rows):
    with p.open("x", encoding="utf8", newline="") as f:
        table = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        table.writeheader()
        for row in rows:
            table.writerow({k: format(v, ".13g") if isinstance(v, float) else v
                            for k, v in row.items()})


def inventory(run):
    need(sha(HOME/"manifest.json") == LOCK, "public manifest")
    meta = read(HOME/"manifest.json")
    for k, h in meta["inputs"].items():
        need(sha(BASE/k) == h, k)
    for k, h in meta["outputs"].items():
        need(sha(HOME/k) == h, k)
    need(sha(run/"predictions.json") == sha(HOME/"predictions.json"), "batch")
    lock = read(HOME/"predictions.json")
    need(len(lock["files"]) == 229, "frozen count")
    for k, h in lock["files"].items():
        need(sha(run/k) == h, k)
    with (HOME/"trials.csv").open(encoding="utf8", newline="") as f:
        table = list(csv.DictReader(f))
    trials = {(a["view"], a["method"], a["band"], a["layer"]): a for a in table}
    need(len(trials) == len(table) == meta["rows"] == 540, "trials")
    return lock, trials


def case(run, polar, lock, name):
    sys.path.insert(0, str(HERE.parent/"R278"))
    from terrain278 import masks
    station = name[0]
    p = read(REC/"E042/predictions.json")["views"][name]
    h = read(REC/"E042/scores.json")[station]["reference_sha256"]
    cfg = lock["config"]["views"][name]
    need(cfg["input"] == p["input_sha256"], "image lock")
    pair = signed(polar/"run/inputs"/(name+".npz"), cfg["input"],
                  ("left", "right", "valid_left", "valid_right", "K", "baseline_m"))
    l, r, vl, vr, k, b = pair
    need(np.array_equal(k, K) and float(b) == .30156027102057065, "calibration")
    need(all(a.shape == (1216, 1936) for a in (l, r, vl, vr)), "image dimensions")
    d, = signed(polar/"run/predictions"/(name+".npz"), p["prediction_sha256"], ("disparity_px",))
    q, z, t = signed(polar/"eval"/(station+".npz"), h, ("q", "depth_m", "disparity_px"))
    need(all(a.shape == l.shape for a in (q, z, t, d)), "shape")
    need(q.dtype == vl.dtype == vr.dtype == bool, "valid")
    zz = z[CROP][q[CROP]].astype(float)
    need(np.all(zz > 0) and np.allclose(FB/zz, t[CROP][q[CROP]], atol=1e-9, rtol=0),
         "reference closure")
    d0, zt, dt = (a[Y, X].astype(float) for a in (d, z, t))
    tt = q[Y, X] & masks(station)["lower"][Y, X]
    original = np.isfinite(d0) & (d0 > 0)
    z0 = np.divide(FB, d0, out=np.full_like(d0, np.nan), where=original)
    main = tt & original
    fine = main & (abs(z0-zt) <= 1) & (abs(d0-dt) <= 1)

    def load(rel, keys):
        key = name+"/"+rel+".npz"
        arrays = signed(run/key, lock["files"][key], keys)
        need(all(x.shape == (385, 1281) for x in arrays), "view")
        return arrays

    raw, weight = load("prior", ("raw", "gate"))
    good = (d[CROP] > 0) & np.isfinite(d[CROP]) & vl[CROP]
    good[:, :368] = False
    need(np.array_equal(raw, np.where(good, d[CROP], 0)), "original disparity")
    iy, ix = Y-408, X-326
    need(np.array_equal(good[iy, ix], original) and
         np.all((weight >= 0) & (weight <= 1)) and not weight[~good].any() and
         (weight > 0).sum() == cfg["gate"], "weight")
    maps = {"SGBM": (z0, original, None)}
    for m in NAMES[1:]:
        depth, alpha = load("F" if m == "F" else m+"/final_view", ("z", "alpha"))
        depth = depth.astype(float)
        if m == "D":
            dz, da = depth, alpha
        if m == "F":
            calc = dz.copy()
            use = (weight > 0) & (dz > 0) & (da > 0) & (da <= 1)
            calc[use] += weight[use].astype(float)*(FB/raw[use].astype(float)-dz[use])
            need(np.array_equal(alpha, da) and np.allclose(calc, depth, rtol=0, atol=1e-9), "F")
        a, u = alpha[iy, ix], depth[iy, ix]
        ok = np.isfinite(u) & (u > 0) & (a > 0) & (a <= 1)
        maps[m] = u, ok, ok & (a >= .5)
    return dict(name=name, pair=pair[:4], z=zt, t=dt, d0=d0, w=weight[iy, ix].astype(float),
                maps=maps, fine=fine, main=main, tt=tt)


def mean(x):
    return float(x.mean()) if x.size else None


def compare(case, trials):
    """Independent repeat of 5 x 3 x 6 archived rows per exposure."""
    delta = 0.
    fine, main, tt, z = (case[k] for k in ("fine", "main", "tt", "z"))
    for name, (pred, ok, half) in case["maps"].items():
        signed_error = np.where(ok, pred-z, np.nan)
        for band, sl in (("bpooled", slice(None)), ("b480", slice(64)), ("b672", slice(64, 128))):
            f = fine[sl]
            for tag, mask in (("main", main), ("fine", fine), ("nonfine", main & ~fine),
                              ("outside", tt & ~main), ("tt", tt), ("edge", None)):
                row = trials[case["name"], name, band, tag]
                if mask is None:
                    e = signed_error[sl]
                    values = abs(e[:, 4:]-e[:, :-4])[f[:, 4:] & f[:, :-4]]
                else:
                    values = abs(signed_error[sl][mask[sl]])
                    if half is not None:
                        need(int(row["half"]) == (half[sl] & mask[sl]).sum(), "half")
                good = values[np.isfinite(values)]
                missed = values.size-good.size
                counts = (values.size, good.size, missed, missed+int((good > 1).sum()))
                need(tuple(int(row[k]) for k in ("n", "answered", "missing", "fail")) == counts,
                     (case["name"], name, band, tag))
                capped = (np.minimum(good, 1).sum()+missed)/values.size if values.size else None
                for k, v in (("capped_mm", capped), ("conditional_mae_mm", mean(good)),
                             ("complete_mae_mm", None if missed else mean(good))):
                    if v is None:
                        need(row[k] == "", "undefined")
                    else:
                        delta = max(delta, abs(v*1000-float(row[k])))
    need(delta < 1e-8, "metrics")
    return delta


def buckets(t):
    a = abs(t)
    return (a < .005, (a >= .005) & (a < .015), a >= .015, np.ones(a.shape, bool))


def edges(case):
    fine, z = case["fine"], case["z"]
    edge = fine[:, 4:] & fine[:, :-4]

    def diff(a):
        return a[:, 4:][edge]-a[:, :-4][edge]

    t = diff(z)
    rows = []
    for method, (pred, ok, _) in case["maps"].items():
        h = diff(pred)
        answer = (ok[:, 4:] & ok[:, :-4])[edge]
        raw = abs(h-t)
        loss = np.where(answer, np.minimum(1., raw), 1.)
        if method == "SGBM":
            need(answer.all(), "edge support")
            s, base = h, loss
        gain = base-loss
        net = float(gain.sum())
        group = []
        for label, keep in zip(BINS, buckets(t), strict=True):
            n, yes = int(keep.sum()), keep & answer
            changes = gain[keep]
            diff_amp = abs(h[yes])-abs(s[yes])
            better = gain[yes] > 0
            expand = (diff_amp > 0) & (s[yes]*h[yes] > 0) & better
            part = float(changes.sum())
            group.append(dict(view=case["name"], method=method, bin=label, n=n,
                              missing=n-int(yes.sum()), capped_sum_mm=1000*float(loss[keep].sum()),
                              capped_mm=mean(1000*loss[keep]), answered_mae_mm=mean(1000*raw[yes]),
                              abs_t_mm=mean(1000*abs(t[keep])), abs_h_mm=mean(1000*abs(h[yes])),
                              gain_sum_mm=1000*part, gain_per_all_mm=1000*part/t.size if t.size else None,
                              share=part/net if n and net > 0 else None,
                              win=int((changes > 0).sum()), tie=int((changes == 0).sum()),
                              lose=int((changes < 0).sum()), shrink=int((diff_amp < 0).sum()),
                              same=int((diff_amp == 0).sum()), grow=int((diff_amp > 0).sum()),
                              flip=int((h[yes]*s[yes] < 0).sum()), grow_same_sign_win=int(expand.sum()),
                              grow_same_sign_gain_mm=1000*float(gain[yes][expand].sum())))
        for k in ("n", "missing", "capped_sum_mm", "gain_sum_mm", "win", "tie", "lose",
                  "shrink", "same", "grow", "grow_same_sign_win"):
            need(math.isclose(sum(x[k] for x in group[:3]), group[3][k], abs_tol=1e-7), k)
        rows.extend(group)
    return rows


def decision(rows):
    a, b, c, total = [r for r in rows if r["method"] == "G"]
    net = total["gain_sum_mm"] if total["n"] else None
    frac = a["share"]
    return dict(view=total["view"], n=total["n"], total_gain_mm=net, fraction_small=frac,
                small_ge80=frac >= .8 if frac is not None else None,
                large_nonwin=c["gain_sum_mm"] <= 0 if c["n"] else None,
                both=(net > 0 and a["gain_sum_mm"] >= .8*net and c["gain_sum_mm"] <= 0)
                if a["n"] and c["n"] else None)


def main():
    ap = argparse.ArgumentParser()
    for k in ("polar", "run", "out"):
        ap.add_argument("--"+k, required=True, type=Path)
    args = ap.parse_args()
    lock, trials = inventory(args.run)
    data, decisions, differences = [], [], {}
    for name in VIEWS:
        sample = case(args.run, args.polar, lock, name)
        differences[name] = compare(sample, trials)
        group = edges(sample)
        for row in group:
            if row["bin"] != "all":
                continue
            old = trials[name, row["method"], "bpooled", "edge"]
            need(int(old["n"]) == row["n"] and int(old["missing"]) == row["missing"], "edges")
            if row["n"]:
                need(abs(float(old["capped_mm"])-row["capped_mm"]) < 1e-8, "pooled")
        data.extend(group)
        decisions.append(decision(group))
        print(name, decisions[-1])
        del sample
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/"edges.csv", data)
    write(args.out/"claims.csv", decisions)
    checks = dict(manifest=LOCK, frozen=sha(HOME/"predictions.json"), files=len(lock["files"]),
                  inputs=len(read(HOME/"manifest.json")["inputs"]), trials=len(trials),
                  max_abs_diff_mm=differences, numpy=np.__version__, code=sha(HERE/"edges.py"),
                  tables={k: sha(args.out/k) for k in ("edges.csv", "claims.csv")})
    with (args.out/"checks.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(checks, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
