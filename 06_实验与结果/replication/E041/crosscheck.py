"""Post-readout checks against the author's pinned camera code and original traces.

Run with python -B and CUDA_VISIBLE_DEVICES=-1. No GPU, optimizer or native rasterizer.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import independent as q


HERE = Path(__file__).resolve().parent
LOCAL = q.W & (400 * q.D2 <= 729 * 1024)
DISTRICTS = dict(inner=q.L, surround=LOCAL & ~q.L, outside=q.W & ~LOCAL)
PIN = {"scene41.py": "2b85eec98b96c6bc51fe5a5b0b18775b80fe04edd912f6bde9f7ddc6633d9898",
       "render41.py": "4109f82c7b55301bee3fe4830e1b18e840e4531ba7d8e8880a83f7d8d97d2905"}


def check(ok, where):
    if not ok:
        raise ValueError(where)


def csv_rows(path):
    with path.open(encoding="utf8", newline="") as fd:
        return list(csv.DictReader(fd))


def source_test(folder):
    # Load only the two source files needed for the post-hoc camera audit.
    for name, sha in PIN.items():
        check(hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha, name)
    sys.path.insert(0, str(folder))
    import render41
    import scene41
    render41.torch.set_num_threads(1)
    render41.torch.set_num_interop_threads(1)
    check(not render41.torch.cuda.is_initialized(), "unexpected GPU")
    train = scene41.train_targets()
    target = np.zeros((2, 96, 128), dtype=bool)
    target[0, 5:91, 37:123] = True
    target[1, 5:91, 5:91] = True
    check(np.array_equal(train, target), "train support")
    check(np.array_equal(scene41.masks()["local"], LOCAL), "local mask")
    # Check actual 3x3 integration nodes, not only integer pixel centers.
    du = np.arange(128*3) / 3 - 1/3
    dv = np.arange(96*3) / 3 - 1/3
    r, v = np.meshgrid(du, dv)
    worst = 0.
    for a in (0., 1.2):
        u = scene41.on_left(r, v, a)
        z = 30 + a * np.maximum(1-((u-79.5)**2 + (v-47.5)**2) / 256, 0)**2
        worst = max(worst, float(np.max(abs(u - 960/z - r))))
    check(worst < 1e-10, "inverse on sample grid")
    changed = {}
    for seed in q.SEEDS:
        flat, pit = (scene41.stereo(seed, a) for a in (0., 1.2))
        diff = flat != pit
        check(not diff[0].any() and diff[1].any() and not diff[~target].any(), "matched pair")
        changed[seed] = int(diff[1].sum())
    matrices = {}
    for b in (0, 10):
        view, full, tx, ty = render41.matrix(scene41.K, b)
        check((tx, ty) == (2/3, 1/2) and view[0, 3] == -b, "matrix")
        matrices[b] = full
    check(not render41.torch.cuda.is_initialized(), "GPU initialization")
    return matrices, dict(train_pixels=int(target[0].sum()), per_view_nodes=r.size,
                          max_inverse_px=worst, left_changed=0, right_changed=changed)


def project_error(p, matrices):
    # CPU replay of column-style P V and homogeneous pixel transform.
    worst = 0.
    h = np.concatenate((p, np.ones_like(p[..., :1])), axis=2)
    for baseline, matrix in matrices.items():
        clip = h @ matrix.T
        actual = (clip[..., :2] / clip[..., 3:] + 1) * [64, 48] - 0.5
        expected = np.stack(q.uv(p, baseline), axis=2)
        worst = max(worst, float(np.max(abs(actual - expected))))
    return worst


def trace_values(raw, frame):
    t, i = int(frame["step"]), int(frame["arm"])
    truth, start = q.ARMS[i]
    z, a, h, p = (raw[f"{key}_{t}"].astype(float) for key in ("z", "a", "harmonic", "pos"))
    check((a >= 0.1).all(), "audit assumed full support")
    ref = 30 + truth * q.T
    target = float(frame["ref"])
    d = p - raw["pos_0"]
    values = dict(seed=int(frame["seed"]), amp=truth, init=start, step=t,
                  mse=float(frame["mse"]), psnr=float(frame["psnr"]),
                  move_xyz=np.linalg.norm(d, axis=2).mean(),
                  move_xy=np.hypot(d[..., 0], d[..., 1]).mean(), move_z=abs(d[..., 2]).mean(),
                  core=float(frame["core_z"]), rim=float(frame["ring_z"]),
                  ref_core=q.mean(ref, q.C), ref_rim=q.mean(ref, q.R),
                  depth=float(frame["depth"]), target=target, signed=float(frame["depth"])-target,
                  error=float(frame["error"]), common_error=float(frame["error"]),
                  harmonic_error=abs(q.contrast(h, q.W) - target), minimum_weight=a[q.W].min(),
                  center_depth=float(frame["center_depth"]),
                  center_error=abs(float(frame["center_depth"]) - target))
    if t == 0 and frame["mode"] == "free":
        values["descent_core_rim"] = -q.contrast(raw["grad_z_0"].astype(float), q.W)
    if t == 1:
        values["step_core_rim"] = float(frame["center_delta"])
    for key, mask in dict(core=q.C, rim=q.R, local=LOCAL, grid=q.W).items():
        values["n_"+key] = int(mask.sum())
        values["coverage_"+key] = 1.
        values["mae_"+key] = q.mean(abs(z-ref), mask)
        if key in ("grid", "local"):
            values["center_mae_"+key] = q.mean(abs(p[..., 2]-ref), mask)
    return p, values, {k: q.mean(abs(z-ref), m) for k, m in DISTRICTS.items()}


def main(batch, sources, out):
    matrices, camera = source_test(sources)
    frames = {(int(f["seed"]), int(f["arm"]), f["mode"], int(f["step"])): f
              for f in csv_rows(HERE / "readout/frames.csv")}
    diffs, sizes = defaultdict(float), defaultdict(int)
    worst, psnr_flags, trials = 0., 0, []
    for pair in csv_rows(HERE / "readout/checks.csv"):
        seed, arm, mode = int(pair["seed"]), int(pair["arm"]), pair["mode"]
        folder = batch / f"{seed}-{arm}-{mode}"
        state = folder / "state.npz"
        check(hashlib.sha256(state.read_bytes()).hexdigest() == pair["sha256"], "state changed")
        trace = json.loads((folder / "trace.json").read_text(encoding="utf8"))
        check([r["step"] for r in trace] == list(q.STEPS), "steps")
        endpoints = []
        with np.load(state, allow_pickle=False) as raw:
            for r in trace:
                idx = seed, arm, mode, r["step"]
                p, vals, sectors = trace_values(raw, frames[idx])
                worst = max(worst, project_error(p, matrices))
                check(r["mode"] == mode and set(r)-set(vals) == {"mode", "mean_sigma", "mean_opacity"}, idx)
                for k, v in vals.items():
                    diff = float(abs(r[k] - v))
                    sizes[k] += 1
                    diffs[k] = max(diffs[k], diff)
                    if k == "psnr" and diff >= 1e-8:
                        psnr_flags += 1
                    tol = 1e-5 if k == "psnr" else 1e-7 if k.startswith("move_") else 1e-11
                    check(diff <= tol, (idx, k, v, r[k], diff))
                if r["step"] in (0, 160):
                    endpoints.append(dict(**vals, **sectors))
        first, last = endpoints
        change = {k: last[k]-first[k] for k in (
            "error", "harmonic_error", "center_error", "mae_grid", "mae_local", "mse", *DISTRICTS)}
        residual = sum(change[k]*m.sum() for k, m in DISTRICTS.items())/q.W.sum() - change["mae_grid"]
        check(abs(residual) < 1e-12, "partition")
        trials.append(dict(seed=seed, arm=arm, mode=mode, **change))
    check(len(trials) == 64 and worst < 1e-10, "trajectory count or camera")
    camera.update(max_projection_px=worst, centers_per_eye=len(frames)*q.W.size)
    summary = dict(camera=camera, abs_max=diffs, checked=sizes, psnr_ge_1e_8=psnr_flags,
                   pixels={k: int(m.sum()) for k, m in DISTRICTS.items()})
    for mode in q.MODES:
        group = [r for r in trials if r["mode"] == mode]
        biased = [r for r in group if r["arm"] in (0, 2, 5, 7)]
        group_stats = {k: sum(r[k] > 0 for r in biased)
                       for k in ("mae_grid", "mae_local", *DISTRICTS)}
        group_stats["all_mse_drop"] = sum(r["mse"] < 0 for r in group)
        for metric in ("error", "harmonic_error", "center_error"):
            group_stats["failures_"+metric] = [
                (r["seed"], r["arm"]) for r in group
                if r["arm"] in q.GATES and -r[metric] < q.GATES[r["arm"]]]
        summary[mode] = group_stats
    out.mkdir(exist_ok=True, parents=True)
    report = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    (out / "comparison.json").write_text(report, encoding="utf8", newline="\n")
    with (out / "delta.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=trials[0], lineterminator="\n")
        w.writeheader()
        w.writerows(trials)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.batch, args.sources, args.out)
