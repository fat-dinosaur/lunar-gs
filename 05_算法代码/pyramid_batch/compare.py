"""Compare independently timed runs generated exclusively by benchmark.py."""

import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.dont_write_bytecode = True
from benchmark import digest, groups, fit_kwargs, pb

ROOT = Path(__file__).resolve().parent / "outputs"
MODES = ("native", "isolated", "gpu")
STAGES = ("init_m", "init_mean_m", "centers_m", "mean_m")


def _write_csv(filename, rows):
    with filename.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _arrays(name, report):
    with np.load(ROOT / name / "arrays.npz") as data:
        arrays = {key: data[key] for key in data.files}
    if report["output_sha256"] != {k: digest(v.tobytes()) for k, v in arrays.items()}:
        raise ValueError("local outputs and metadata do not match")
    return arrays


def _errors(diff):
    d = np.abs(diff.astype(np.float64))
    return {"abs_max": float(d.max()), "mae": float(d.mean()),
            "rmse": float(np.sqrt(np.mean(d**2)))}


def _analyze(cfg, jobs, runs, left, right):
    cases = []
    diff = {k: [] for k in (*STAGES, "opacity", "fitted")}
    for group, (images, _, patches, ids) in jobs.items():
        for i, (patch, label) in enumerate(zip(patches, ids)):
            scene = [{k: runs[m][group + "_" + k][i].astype(np.float64) for k in diff}
                     for m in (left, right)]
            a, b = scene
            for k in diff:
                diff[k].append((b[k] - a[k]).ravel())
            if group == "sheets":
                truth = np.full(images.shape[2:], patch * cfg["gsd_m"])
            else:
                sim, kind = patch
                truth = sim.ground(kind)
            roi = np.zeros_like(truth, dtype=bool)
            margin = cfg["margin_px"]
            roi[margin:-margin, margin:-margin] = True
            support = [roi & (d["opacity"] >= cfg["opacity_threshold"]) for d in scene]
            valid = support[0] & support[1]
            row = dict(reference=left, candidate=right, scene=label, common=int(valid.sum()),
                       target=int(roi.sum()), flips=int(np.count_nonzero(support[0] ^ support[1])))
            for suffix, result in zip(("ref", "candidate"), scene):
                dz = (result["mean_m"] - truth)[valid]
                row["grid_rmse_m_" + suffix] = _errors(dz)["rmse"]
                row["bias_m_" + suffix] = float(dz.mean())
                row["image_rmse_" + suffix] = _errors((result["fitted"] - images[i])[:, roi])["rmse"]
                for stage in STAGES:
                    depth = "" if group == "sheets" else float(sim.measure(
                        np.where(valid, result[stage], np.nan), cfg["require_region_fraction"]))
                    if depth != "" and not math.isfinite(depth):
                        raise ValueError("insufficient valid depth samples")
                    row[stage + "_depth_" + suffix] = depth
            delta = b["mean_m"] - a["mean_m"]
            row["mean_m_abs_max"] = float(np.max(np.abs(delta)))
            row["mean_m_roi_abs_max"] = float(np.max(np.abs(delta[valid])))
            row["mean_m_roi_mae"] = float(np.mean(np.abs(delta[valid])))
            cases.append(row)

    stats = {"arrays": {k: _errors(np.concatenate(v)) for k, v in diff.items()},
             "mask_flips": sum(r["flips"] for r in cases)}
    for metric in ("grid_rmse_m", "image_rmse", "bias_m", *(k+"_depth" for k in STAGES)):
        stats[metric] = _errors(np.array([r[metric+"_candidate"] - r[metric+"_ref"]
                                         for r in cases if r[metric+"_ref"] != ""]))
    return cases, stats


def cold_sheets(mode):
    """Separate fresh process for the analytical first call and two warm calls."""
    torch.set_num_threads(min(3, torch.get_num_threads()))
    cfg, hashes, jobs = groups()
    folder = ROOT / mode
    report = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if report["torch"] != torch.__version__ or report["source_sha256"] != hashes:
        raise ValueError("wrong runtime or source files")
    images, angles, _, _ = jobs["sheets"]
    options = fit_kwargs(cfg, "sheets")
    device = "cuda" if mode == "gpu" else "cpu"
    times, equal = [], []
    for _ in range(3):
        start = time.perf_counter()
        out = pb.fit_scene_batch(images, angles, cfg["gsd_m"], device=device, **options)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        equal.append(all(digest(v.tobytes()) == report["output_sha256"]["sheets_" + k]
                         for k, v in out.items()))
    result = dict(seconds=times, equal=equal, compare_sha256=digest(Path(__file__).read_bytes()))
    (folder / "cold_sheets.json").write_text(json.dumps(result), encoding="utf-8")
    print(mode, result)


def main():
    cfg, hashes, jobs = groups()
    reports = {m: json.loads((ROOT/m/"run.json").read_text(encoding="utf-8")) for m in MODES}
    for report in reports.values():
        if report["source_sha256"] != hashes:
            raise ValueError("source changed since measurement")
        if report["image_sha256"] != {k: digest(job[0].tobytes()) for k, job in jobs.items()}:
            raise ValueError("input stacks changed since measurement")
    runs = {m: _arrays(m, reports[m]) for m in MODES}
    summary = dict(source_sha256=hashes, inputs_sha256=reports["native"]["image_sha256"])
    summary["source_sha256"]["compare.py"] = digest(Path(__file__).read_bytes())
    summary["runtime"] = {}
    timings = []
    for m in MODES:
        report = reports[m]
        runtime = {k: report[k] for k in ("python", "numpy", "scipy", "torch", "cuda_build",
                                          "threads", "device")}
        runtime["output_manifest_sha256"] = digest(json.dumps(
            report["output_sha256"], sort_keys=True).encode())
        checks = report["repeat_checks"]
        runtime["equal"] = sum(int(r["equal"]) for r in checks)
        runtime["check_count"] = len(checks)
        runtime["differences"] = [r for r in checks if not r["equal"]]
        runtime["sheets_fresh_process"] = json.loads(
            (ROOT/m/"cold_sheets.json").read_text(encoding="utf-8"))
        if runtime["sheets_fresh_process"]["compare_sha256"] != summary["source_sha256"]["compare.py"]:
            raise ValueError("rerun analytical benchmark with current compare.py")
        summary["runtime"][m] = runtime
        for entry in report["timings"]:
            result = dict(mode=m, **entry)
            result["chunks"] = "+".join(str(n) for n in entry.get("chunks", []))
            for k in ("allocated_MiB", "reserved_MiB"):
                result.setdefault(k, "")
            timings.append(result)
    # Windows may buffer the monitor's last block if nvidia-smi is terminated.
    # Publish the actual reading count rather than assuming full coverage.
    summary["free_MiB"] = {}
    for filename in ("free_mib.txt", "physical_free.txt"):
        monitor = ROOT / "gpu" / filename
        if monitor.exists():
            samples = [int(n) for n in monitor.read_text().split() if n.isdigit()]
            if samples:
                summary["free_MiB"][filename] = dict(samples=len(samples), minimum=min(samples),
                                                     first=samples[0], maximum=max(samples))
    cases = []
    for a, b in (("native", "gpu"), ("isolated", "gpu"), ("native", "isolated")):
        rows, stats = _analyze(cfg, jobs, runs, a, b)
        summary[a + "_to_" + b] = stats
        cases.extend(rows)

    _write_csv(ROOT/"cases.csv", cases)
    _write_csv(ROOT/"timings.csv", timings)
    for name in ("cases.csv", "timings.csv"):
        summary[name + "_sha256"] = digest((ROOT / name).read_bytes())
    (ROOT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8", newline="\n")
    print(len(cases), "paired rows,", len(timings), "timings,", summary["free_MiB"])


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in MODES:
        cold_sheets(sys.argv[1])
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit("usage: compare.py [native|isolated|gpu]")
