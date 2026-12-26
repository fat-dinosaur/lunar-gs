"""Fresh CUDA process. Verify development digests while sampling system VRAM."""

import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import torch

sys.dont_write_bytecode = True
from benchmark import HERE, digest, fit_kwargs, groups, pb


def main():
    cfg, hashes, jobs = groups()
    torch.set_num_threads(min(3, torch.get_num_threads()))
    folder = HERE / "outputs" / "gpu"
    expected = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if hashes != expected["source_sha256"] or torch.__version__ != expected["torch"]:
        raise ValueError("runtime or sources changed")
    readings = []
    stop = threading.Event()
    begin = time.perf_counter()

    def sample():
        free = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=10)
        readings.append((round(time.perf_counter() - begin, 4),
                         min(int(line) for line in free.splitlines())))

    def monitor():
        while not stop.wait(0.2):
            sample()

    sample()
    watcher = threading.Thread(target=monitor)
    watcher.start()
    rows = []
    try:
        for name in ("wide", "narrow", "four", "eight"):
            images, angles, _, _ = jobs[name]
            if digest(images.tobytes()) != expected["image_sha256"][name]:
                raise ValueError("development input changed")
            for iteration in (0, 1):
                start = time.perf_counter()
                out = pb.fit_scene_batch(images, angles, cfg["gsd_m"], **fit_kwargs(cfg, name))
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                equal = {k: digest(v.tobytes()) == expected["output_sha256"][name + "_" + k]
                         for k, v in out.items()}
                rows.append(dict(group=name, iteration=iteration, seconds=elapsed,
                                 all_arrays_equal=all(equal.values())))
    finally:
        stop.set()
        watcher.join()
        torch.cuda.empty_cache()
    sample()
    result = dict(replay_sha256=digest(Path(__file__).read_bytes()), runs=rows,
                  peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                  min_free_MiB=min(f for _, f in readings), time_s_and_free_MiB=readings)
    (folder / "replay.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n",
                                        encoding="utf-8", newline="\n")
    print(len(readings), "samples, minimum free MiB", result["min_free_MiB"], rows)
    if not all(row["all_arrays_equal"] for row in rows):
        raise ArithmeticError("CUDA replay differs from saved fingerprints")


if __name__ == "__main__":
    main()
