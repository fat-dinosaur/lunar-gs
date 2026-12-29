"""R316 共用读取和验签。输入目录依次为 E042 run、E046 predictions、E059 run、E060 run。"""
import hashlib
import json
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = ROOT / "06_实验与结果/records"
TOPS = (80, 272, 464, 656, 848, 1040)
SHAPE = (1216, 1936)


def check(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(data, dest):
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hashes(paths):
    return {path.relative_to(ROOT).as_posix(): sha(path) for path in paths}


def verified(path, expected):
    check(sha(path) == expected, f"文件与签名不符 {path.name}")
    return np.load(path, allow_pickle=False)


def same(a, b, message):
    check(a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True), message)


def manifests(folders):
    keys = ("E042", "E046", "E059", "E060")
    files = [REC / k / "predictions.json" for k in keys]
    for folder, public in zip(folders, files, strict=True):
        check(sha(folder / "predictions.json") == sha(public), public.parent.name)
    base, old, prev, new = map(read, files)
    check(sha(files[0]) == old["base_sha256"], "E042 → E046")
    check(tuple(prev["settings"]["tops"]) == TOPS, "条带")
    for name, sig in new["settings"]["code"].items():
        check(sha(ROOT / name) == sig, name)
    check(new["settings"]["code"][files[2].relative_to(ROOT).as_posix()] == sha(files[2]),
          "E059 → E060")
    return (base, old, prev, new), hashes(files)


def get_j(paths, locks, s):
    file = paths[1] / f"{s}_J.npz"
    with verified(file, locks[1]["stations"][s]["predictions"]["J"]["sha256"]) as f:
        d = f["disparity_px"]
    check(d.shape == SHAPE, "J 全幅")
    return d


def strips(paths, locks, s, j):
    for top in TOPS:
        row = slice(top + 16, top + 80)
        file = f"{s}_{top}.npz"
        before = locks[2]["stations"][s]
        after = locks[3]["stations"][s]
        check(before["fb"] == after["fb"], "fₓ b")
        with verified(paths[2] / file, before["files"][file]) as a:
            d0, d1, m = a["d0"], a["d1"], a["M"]
        with verified(paths[3] / file, after["files"][file]) as b:
            same(m, b["M"], "E059 M 与 E060 M 不同")
            joint = b["joint"]
        check(np.array_equal(np.isfinite(m), np.isfinite(d0) | np.isfinite(d1)), "M 支持")
        check(all(x.shape == (64, SHAPE[1]) for x in (m, d0, d1, joint)), "条带形状")
        yield row, j[row], joint, d0, d1, m


def count(mask):
    return int(np.count_nonzero(mask))
