"""Development only. No adjustable seeds, input roles or solver configuration."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

from source import HERE, source


def command(file, *args):
    result = subprocess.run([sys.executable, "-B", HERE/file, *args], check=True,
                            stdout=subprocess.PIPE)
    return result.stdout.decode("ascii").splitlines()


def predict_demo(folder):
    root, public, package = folder/"source", folder/"public", folder/"package"
    with source() as mod:
        mod.build_demo(root)
        mod.export_public(root, public)
    key = sha256((public/"input.json").read_bytes()).hexdigest()
    flags = ("--demo", "--public", public, "--out", package)
    started = perf_counter()
    for i in ("0", "1"):
        lines = command("predict.py", key, "predict", *flags, "--worker", i, "--workers", "2")
        if len(lines) != 9 or any(not line.endswith("saved") for line in lines):
            raise RuntimeError("incomplete development worker")
        print("development shard", i, round(perf_counter()-started, 3), flush=True)
    lines = command("predict.py", key, "predict", *flags)
    if len(lines) != 18 or any(not line.endswith("verified") for line in lines):
        raise RuntimeError("incomplete resume")
    pin, = command("predict.py", key, "seal", *flags)
    second, = command("predict.py", key, "seal", *flags)
    if pin != second or pin != sha256((package/"prediction.json").read_bytes()).hexdigest():
        raise RuntimeError("nonrepeatable development seal")
    with (folder/"commitment.sha256").open("xb") as f:
        f.write((pin+"\n").encode())
    print("input", key, "prediction", pin, flush=True)


def replay_demo(folder):
    common = ("--demo", "--package", folder/"package", "--commitment", folder/"commitment.sha256",
              "--root", folder/"source")
    command("replay.py", *common, "--out", folder/"first")
    command("replay.py", *common, "--out", folder/"second")
    row = (folder/"first/summary.json").read_bytes()
    if row != (folder/"second/summary.json").read_bytes():
        raise RuntimeError("different replay")
    print(json.dumps(json.loads(row), indent=2))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        predict_demo(Path(tmp))
        replay_demo(Path(tmp))
