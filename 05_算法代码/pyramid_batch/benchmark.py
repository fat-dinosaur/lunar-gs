"""Closed development benchmark. Never opens shared images, results or fit caches."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import scipy
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE.parent / "pyramid_demo")]
from lunargs import pyramid_batch as pb
import develop


def digest(x):
    return hashlib.sha256(x).hexdigest()


def groups():
    cfg, patch_cls, hashes = develop._sources()
    hashes.update({p.name: digest(p.read_bytes()) for p in (Path(pb.__file__), Path(__file__))})
    jobs = {}
    for name in ("wide", "narrow", "four", "eight"):
        frames, patches, ids = [], [], []
        angles = cfg["views"][name]
        for diameter in ((8, 4, 16) if name == "wide" else (8,)):
            for texture in (3, 9):
                patch = patch_cls.make(cfg, texture, diameter)
                for kind in ("P", "M"):
                    frames.append(patch.image_stack(kind, angles, noise_sd=cfg["noise_sd"],
                                                    noise_seed=1000 + texture))
                    patches.append((patch, kind))
                    ids.append(f"{name}-{texture}-{diameter}-{kind}")
        jobs[name] = np.stack(frames), angles, patches, ids
    # Exactly known height in grid pitches, extended beyond the image.
    angles = [-18., 7., 21.]
    a = np.deg2rad(angles)[:, None, None]
    y, u = np.mgrid[:32, :48]
    sheets = []
    heights = [-1.2, 0., 0.8]
    for z in heights:
        x = (u - 23.5 + z * np.sin(a)) / np.cos(a)
        sheets.append(0.41 + 0.18 * np.cos(0.8 * x + 0.2 * y) + 0.10 * np.sin(x))
    jobs["sheets"] = (np.stack(sheets), angles, heights, [f"sheet-{z}" for z in heights])
    return cfg, hashes, jobs


def fit_kwargs(cfg, name):
    return dict(steps=cfg["steps"], seed=cfg["fits"][0], chunk_rows=cfg["chunk_rows"],
                detector_sigma_px=cfg["detector_sigma_px"], **cfg["stereo"],
                noise_sd=0. if name == "sheets" else cfg["noise_sd"])


def measure(directory, gpu):
    cfg, hashes, jobs = groups()
    timed = []
    arrays = {}
    checks = []
    calls = []
    original = pb._fit

    def observed(images, *args):
        calls.append(len(images))
        return original(images, *args)

    def run(name, limit, tag, first=False):
        data, angles, _, _ = jobs[name]
        args = fit_kwargs(cfg, name)
        if first:
            data = data[:1]
        calls.clear()
        if gpu and not first:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if gpu:
            out = pb.fit_scene_batch(data, angles, cfg["gsd_m"], max_batch=limit, **args)
            torch.cuda.synchronize()
        else:
            # Direct calls to the unmodified scalar function.
            out_list = [pb.ref.fit_scene(im, angles, cfg["gsd_m"], **args) for im in data]
            out = {k: np.stack([r[k] for r in out_list]) for k in out_list[0]}
        seconds = time.perf_counter() - start
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ArithmeticError("non-finite result")
        row = dict(group=name, pass_name=tag, scenes=len(data), cap=limit,
                   seconds=seconds, scenes_per_s=len(data)/seconds)
        if gpu:
            row.update(chunks=calls.copy(), allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                       reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
        timed.append(row)
        return out

    def check(name, tag, left, right):
        checks.append(dict(group=name, comparison=tag,
                           equal=all(np.array_equal(left[k], right[k]) for k in left),
                           max_abs={k: float(np.abs(left[k]-right[k]).max()) for k in left}))

    pb._fit = observed  # count actual internal batch sizes, including tail batches
    try:
        cold = run("wide", 1, "cold", True)
        for name in jobs:
            cap = {"wide": 12, "narrow": 4, "four": 4, "eight": 4, "sheets": 3}[name] if gpu else 1
            out = run(name, cap, "warm")
            arrays.update({name + "_" + k: v for k, v in out.items()})
            if name == "wide":
                check(name, "cold_first", cold, {k: v[:1] for k, v in out.items()})
            if gpu or name == "sheets":
                check(name, "repeat", out, run(name, cap, "repeat"))
            if gpu:
                for smaller in {"wide": (1, 2, 4, 6, 8), "narrow": (1,), "four": (1, 2),
                                "eight": (1, 2), "sheets": (1,)}[name]:
                    check(name, f"cap_{smaller}", out, run(name, smaller, "split"))
    finally:
        pb._fit = original
        if gpu:
            torch.cuda.empty_cache()

    np.savez(directory / "arrays.npz", **arrays)
    report = dict(source_sha256=hashes, python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, torch=torch.__version__, cuda_build=torch.version.cuda,
                  threads=torch.get_num_threads(), device=torch.cuda.get_device_name() if gpu else "cpu",
                  image_sha256={k: digest(v[0].tobytes()) for k, v in jobs.items()},
                  output_sha256={k: digest(v.tobytes()) for k, v in arrays.items()},
                  timings=timed, repeat_checks=checks)
    (directory / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8", newline="\n")
    print(report["device"], len(timed), "timings", sum(r["seconds"] for r in timed),
          "seconds", sum(r["equal"] for r in checks), "of", len(checks), "checks equal")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("native", "isolated", "gpu"))
    args = parser.parse_args()
    torch.set_num_threads(min(3, torch.get_num_threads()))
    directory = HERE / "outputs" / args.mode
    directory.mkdir(parents=True, exist_ok=False)
    monitor = None
    if args.mode == "gpu":
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
             "-lms", "200", "-f", str(directory / "free_mib.txt")],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        measure(directory, args.mode == "gpu")
    finally:
        if monitor is not None:
            monitor.terminate()
            monitor.wait(timeout=10)


if __name__ == "__main__":
    main()
