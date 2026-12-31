"""生成或逐数组核对五组训练场。仅使用既有终场与固定相机。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "05_算法代码" / "ellipsoid_gs"))
import field
import lift74
import orbit75 as orbit


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_input(zer):
    rec = ROOT / "06_实验与结果/records/E073/predictions.json"
    lock = json.loads(rec.read_text(encoding="utf-8"))["files"]
    for name in ("settings.json", "adaptive/final.npz"):
        if digest(zer/name) != lock["zer/"+name]:
            raise ValueError("E073 zer 文件指纹不符")
    camera = json.loads((zer/"settings.json").read_text(encoding="utf-8"))["camera"]
    return field.read(zer/"adaptive/final.npz"), camera


def write_or_verify(path, arrays):
    if not path.exists():
        with path.open("xb") as dest:
            np.savez(dest, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        if set(saved) != set(arrays):
            raise ValueError("文件字段冲突")
        for k, value in arrays.items():
            if saved[k].dtype != value.dtype:
                raise ValueError("文件精度冲突")
            np.testing.assert_array_equal(saved[k], value)


def build(zer, folder, arms, lift=True):
    source, camera = read_input(zer)
    for name in arms:
        root = folder/name
        root.mkdir(parents=True, exist_ok=True)
        data, meta = orbit.update(source, camera, name)
        field.validate(data)
        write_or_verify(root/"final.npz", data)
        write_or_verify(root/"actions.npz", {"id": source["id"], **meta})
        field.read(root/"final.npz")
        if lift:
            maps = lift74.lift(root/"final.npz", camera)
            write_or_verify(root/"lift.npz", maps)
        print(name, int(meta["applied"].sum()), digest(root/"final.npz"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zer", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fields-only", action="store_true")
    parser.add_argument("--arm", choices=orbit.ARMS)
    a = parser.parse_args()
    build(a.zer, a.folder, (a.arm,) if a.arm else orbit.ARMS, not a.fields_only)
