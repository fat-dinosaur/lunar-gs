"""Post-hoc paired background overlap. No training, trace or camera code needed."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

import independent as q


BACKGROUND = q.W & (400 * q.D2 > 729 * 1024)


def split_badness(x, y):
    pair = (np.abs(x) + np.abs(y)) / 2
    different = abs(x - y) / 2
    overlap = np.where(x*y > 0, np.minimum(abs(x), abs(y)), 0.)
    if not np.allclose(pair, different + overlap, atol=1e-12, rtol=0):
        raise ValueError("pairwise partition")
    return float(pair.mean()), float(different.mean()), float(overlap.mean())


def load(base, seed, arm, digest):
    path = base / f"{seed}-{arm}-free" / "state.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("different input")
    with np.load(path, allow_pickle=False) as p:
        return {k: p[k].astype(float) for k in (
            "a_0", "a_160", "z_0", "z_160", "pos_0", "pos_160", "grad_z_0")}


def run(base, out):
    with (Path(__file__).parent / "readout/checks.csv").open(encoding="utf8", newline="") as f:
        manifests = {(int(r["seed"]), int(r["arm"])): r["sha256"]
                     for r in csv.DictReader(f) if r["mode"] == "free"}
    values = []
    for seed in q.SEEDS:
        a, b = (load(base, seed, i, manifests[seed, i]) for i in (2, 5))
        for k in ("a_0", "z_0", "pos_0"):
            if not np.array_equal(a[k], b[k]):
                raise ValueError("initial states")
        for s in (a, b):
            if not (q.valid(s["z_160"], s["a_160"]) & q.valid(s["z_0"], s["a_0"])).all():
                raise ValueError("support assumption")
        grad_diff = (a["grad_z_0"] - b["grad_z_0"])[BACKGROUND]
        for field, initial, final in (("render", "z_0", "z_160"), ("label", "pos_0", "pos_160")):
            def residual(s, t):
                z = s[t] if field == "render" else s[t][..., 2]
                return z[BACKGROUND] - 30.

            before = float(abs(residual(a, initial)).mean())
            x, y = residual(a, final), residual(b, final)
            pair, different, overlap = split_badness(x, y)
            values.append(dict(seed=seed, field=field, pixels=int(BACKGROUND.sum()),
                               equal_initial_z_grad=int((grad_diff == 0).sum()),
                               initial_mae=before, pair_mae=pair, half_difference=different,
                               same_sign_overlap=overlap, overlap_share=overlap/pair,
                               same_sign=int((x*y > 0).sum())))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=values[0], lineterminator="\n")
        w.writeheader()
        w.writerows(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.batch, args.out)
