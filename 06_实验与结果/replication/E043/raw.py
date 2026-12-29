"""E043. Recompute from saved state arrays only, independent of training and archive code."""
import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from replay import ARMS, SERIES

Y, X = np.indices((96, 128))
WIN = (Y >= 8) & (Y < 88) & (X >= 40) & (X < 120)
STEPS = (0, 1, 10, 40, 80, 160)
VIEWS = [("N", t) for t in STEPS] + [("R", 0), ("R", 160)]


def masks(u, v):
    r2 = ((u - 79.5)**2 + (v - 47.5)**2) / 256
    return (np.maximum(1 - r2, 0)**2, r2 <= 0.25**2,
            (r2 >= 1.1**2) & (r2 <= 1.35**2), r2 <= 1, r2 <= 1.35**2)


T, CORE, RING, DISK, LOCAL = masks(X, Y)
ZONES = dict(core=CORE, ring=RING, local=LOCAL, window=WIN)
PARTS = dict(disk=DISK, band=LOCAL & ~DISK, bg=WIN & ~LOCAL, window=WIN)


def projection(p):
    return 63.5 + 96*p[..., 0]/p[..., 2], 47.5 + 96*p[..., 1]/p[..., 2]


def contrast(z, core=CORE, ring=RING):
    return z[core].mean() - z[ring].mean()


def shifted(p, truth):
    u, v = projection(p)
    template, core, ring, _, _ = masks(u, v)
    z = p[..., 2]
    residual = z - (30 + truth * template)
    tree = cKDTree(np.column_stack([u.ravel(), v.ravel()]))
    dist, ix = tree.query(np.stack([X, Y], axis=-1), k=2, workers=1)
    if (dist[:, :, 1][WIN] == dist[:, :, 0][WIN]).any():
        raise ValueError("Nearest center is ambiguous")
    nearest = z.ravel()[ix[..., 0]]
    return dict(moving=contrast(residual, core, ring), current_core=int(core.sum()),
                current_ring=int(ring.sum()), nearest=contrast(nearest - (30 + truth*T)),
                max_dist_px=dist[..., 0][WIN].max(),
                max_move_px=np.hypot(u-X, v-Y)[WIN].max())


def coverage(ok):
    return {name: int((region & ok).sum()) for name, region in ZONES.items()}


def support(records):
    ok = np.ones(X.shape, bool)
    minimum = np.inf
    count = 0
    for state in records:
        for view, t in VIEWS:
            z, w = (state[f"{view}{k}_{t}"] for k in "zw")
            if z.shape != X.shape or w.shape != X.shape or w.min() < 0 or w.max() > 1.00001:
                raise ValueError("Invalid rendered fields")
            valid = np.isfinite(z) & np.isfinite(w) & (w >= 0.1)
            ok &= valid
            minimum = min(minimum, w.min())
            count += int((~valid).sum())
    counts = coverage(ok)
    passed = all(10*counts[k] >= 9*zone.sum() for k, zone in ZONES.items())
    return ok, dict(min_weight=minimum, invalid_entries=count, **counts, supported=passed)


def scores(state, case, ok):
    truth = 1.2 * (case // 3)
    init = truth + 0.6 * (case % 3 - 1)
    target = 30 + truth*T
    p0 = state["xyz_0"]
    u, v = projection(p0)
    px = np.hypot(u-X, v-Y).max()
    dz = np.abs(p0[..., 2] - (30 + init*T)).max()
    if dz > 1e-5 or px > 1e-4:
        raise ValueError(f"Case {case} failed initialization check: {dz}, {px}")
    if any((state[f"xyz_{t}"][..., 2] <= 0).any() for t in STEPS):
        raise ValueError("Nonpositive depth")
    p = state["xyz_160"]
    out = dict(initial_px=px, initial_z=dz, ref=contrast(target),
               identity=contrast(p[..., 2]-target), **shifted(p, truth))
    for view, t in (("N", 0), ("R", 0), ("N", 160), ("R", 160)):
        residual = state[f"{view}z_{t}"] - target
        name = view if t else ("start" if view == "N" else "reverse_start")
        out[name] = contrast(residual, CORE & ok, RING & ok)
        for region, zone in PARTS.items():
            out[f"{name}_{region}"] = np.abs(residual[zone & ok]).mean()
    return out


def load(path):
    with np.load(path, allow_pickle=False) as pack:
        state = {k: arr.astype(np.float64) for k, arr in pack.items()}
    if not all(np.isfinite(a).all() for a in state.values()):
        raise ValueError(f"Nonfinite entries: {path}")
    return state


def difference(a, b, names):
    return max(np.abs(a[k]-b[k]).max() for k in names)


def check_initial(batch):
    params = [k + "_0" for k in ("xyz", "alpha", "sigma", "quat", "gray")]
    render = [k + "_0" for k in ("Nz", "Nw", "Nh", "Rz", "Rw", "Rh")]
    params_diff = render_diff = 0
    for i, arm in product(range(6), ARMS):
        for j in ((2, 3) if i in (2, 3) else (i,)):
            left, right = batch[i, arm], batch[j, "N"]
            params_diff = max(params_diff, difference(left, right, params))
            render_diff = max(render_diff, difference(left, right, render))
    flat = batch[1, "N"]
    return dict(param_max=params_diff, readout_max=render_diff,
                flat_start_NR_z=np.abs(flat["Nz_0"]-flat["Rz_0"]).max(),
                flat_start_NR_w=np.abs(flat["Nw_0"]-flat["Rw_0"]).max(),
                flat_start_vjp=max(np.abs(flat["NN_0"]-flat[key+"_0"]).max()
                                   for key in ("NR", "RN", "RR")),
                flat_step1_NR=difference(flat, batch[1, "R"], ("xyz_1",)),
                flat_step1_NN2=difference(flat, batch[1, "N2"], ("xyz_1",)))


def extract(root, out):
    seeds = [s for series in SERIES.values() for s in series]
    expected = {f"{s}-{i}-{arm}" for s, i, arm in product(seeds, range(6), ARMS)}
    found = {p.parent.name for p in root.glob("*/state.npz")}
    if expected != found:
        raise ValueError(f"Unexpected or missing runs: {sorted(expected ^ found)}")
    rows, checks = [], {}
    for seed in seeds:
        batch, hashes = {}, {}
        for key in product(range(6), ARMS):
            path = root / f"{seed}-{key[0]}-{key[1]}" / "state.npz"
            batch[key] = load(path)
            hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        ok, counts = support(batch.values())
        checks[seed] = dict(**counts, **check_initial(batch))
        if not counts["supported"]:
            raise ValueError(f"Insufficient joint support for {seed}: {counts}")
        for (i, arm), state in batch.items():
            row = dict(seed=seed, case=i, arm=arm, sha256=hashes[i, arm])
            rows.append(dict(**row, **scores(state, i, ok)))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "states.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "support.json").write_text(json.dumps(checks, indent=2, allow_nan=False)+"\n",
                                      encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    extract(args.batch, args.out)
