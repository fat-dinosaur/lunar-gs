"""R320 隔离接收。预案和算法冻结后在独立进程运行一次，无预测或计分入口。"""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from types import ModuleType

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


HERE = Path(__file__).resolve()
PUBLIC = HERE.parents[1]
ROOT = HERE.parents[4]
LOCAL = ROOT / "local" / "R320"
FREEZE = "d424db242e015636b69eaf0048bdf4fc6d0999bf"
SOURCE = "0d2d57304ba8af310935baaea388a3128fca30a7"
SOURCE_PATH = "06_实验与结果/reviews/R311/challenge/generator.py"
BLOB = "7a9aa74f4204e40cf88bf57d5839b661b82a2347"
IDS = range(8)  # 已核固定 blob 的 _id，连续全组
CAMERA = ("f", "b", "cx", "cy")
LAYERS = ("disparity", "visible", "edge")


def require(ok):
    if not ok:
        raise RuntimeError("隔离接收未通过，停止交付")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def load_source():
    require(Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() == ROOT)
    git("merge-base", "--is-ancestor", FREEZE, "HEAD")
    rel = (PUBLIC / "PLAN.md").relative_to(ROOT).as_posix()
    require(git("rev-parse", FREEZE + ":" + rel) == git("rev-parse", "HEAD:" + rel))
    spec = SOURCE + ":" + SOURCE_PATH
    require(git("rev-parse", spec).decode().strip() == BLOB)
    raw = git("show", spec)
    source = ModuleType("isolated_generator")
    exec(compile(raw, SOURCE_PATH, "exec"), vars(source))
    return source, sha(raw)


def same(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and a.tobytes(order="C") == b.tobytes(order="C"))


def pack(images, camera):
    require(isinstance(images, np.ndarray) and images.shape == (3, 56, 104))
    require(isinstance(camera, dict) and set(camera) == set(CAMERA))
    inputs = {"images": images}
    for key in CAMERA:
        inputs[key] = np.asarray(camera[key])
        require(inputs[key].shape == ())
    require(all(a.dtype == np.float64 and np.isfinite(a).all() for a in inputs.values()))
    return inputs


def save(path, fields):
    require(all(isinstance(a, np.ndarray) and not a.dtype.hasobject for a in fields.values()))
    with path.open("xb") as f:
        np.savez(f, **fields)
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as check:
        require(check.files == list(fields))
        require(all(same(a, check[k]) for k, a in fields.items()))
    return sha(raw)


def main():
    intake = PUBLIC / "intake.json"
    inp, ref = LOCAL / "input", LOCAL / "ref"
    for dest in (LOCAL.parent, LOCAL, inp, ref):
        require(dest.resolve() == dest)
    require(not any(d.exists() for d in (intake, inp, ref)))
    source, source_sha = load_source()
    inp.mkdir(parents=True, exist_ok=False)
    ref.mkdir(exist_ok=False)
    cases = {}
    for number, index in enumerate(IDS):
        key = f"{number:04d}"
        data = pack(*source.inputs(index))
        images, camera, layers = source.render(index)
        other = pack(images, camera)
        require(all(same(data[k], other[k]) for k in data))
        require(isinstance(layers, dict))
        reference = {k: layers[k] for k in LAYERS if k in layers}
        cases[key] = {"input": save(inp / (key + ".npz"), data),
                      "ref": save(ref / (key + ".npz"), reference)}

    expected = {k + ".npz" for k in cases}
    for folder in (inp, ref):
        require({p.name for p in folder.iterdir()} == expected)
    result = {"source": SOURCE, "source_path": SOURCE_PATH, "blob": BLOB,
              "source_sha256": source_sha, "inputs_identical": True,
              "export_sha256_lf": sha(HERE.read_bytes().replace(b"\r\n", b"\n")),
              "cases": cases}
    with intake.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print("cases", len(cases), "inputs_identical", True)


if __name__ == "__main__":
    main()
