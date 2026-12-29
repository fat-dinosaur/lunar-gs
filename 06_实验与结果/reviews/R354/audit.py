"""按不同批量重算 R354，核对原始锚点、投影和每个输出字段。"""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import platform

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from test_sg import z, diagnose
from test_birth import rotations


def verify(path, args, mode):
    pair, hard, soft = args
    replay, info, (hi, si, new_d, score) = z.run(*args, mode, budget=12288)
    with np.load(path, allow_pickle=False) as src:
        field = dict(src.items())
    z.check(field)
    mem = BytesIO()
    np.savez(mem, **replay)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != hashlib.sha256(mem.getvalue()).hexdigest():
        raise AssertionError("重放文件不一致")
    for name in field:
        assert_array_equal(field[name], replay[name])
        assert_array_equal(field[name][:len(hi)], hard[name][hi])
    n = len(field["xyz"])
    unique = [len(np.unique(z.keys(field["xyz"], right))) for right in (False, True)]
    if unique != [n, n]:
        raise AssertionError("左右像素冲突")
    old = z.take(soft, si)
    new = z.take(field, slice(len(hi), None))
    u, v, d = z.pixels(old["xyz"])
    x, y, changed = z.pixels(new["xyz"])
    # 由校正相机反推目标点，分别核查射线、尺度及灰度。
    err = np.abs(np.array([x-u, y-v, changed-new_d]))
    assert_allclose(err, 0, rtol=0, atol=1e-4)
    assert_allclose(new["scale"], old["scale"]*(d/new_d)[:, None], rtol=3e-7, atol=0)
    assert_array_equal(new["quat"], old["quat"])
    assert_array_equal(new["gray"], pair[0][np.rint(v).astype(int), np.rint(u).astype(int)])
    assert_allclose(new["alpha"], .45+.40*(score-.65)/.35, rtol=0, atol=1e-7)
    f = rotations(field["quat"]) * field["scale"][:, None, :]
    eigen = np.linalg.eigvalsh(f @ f.transpose(0, 2, 1))
    if not np.all(eigen > 0):
        raise AssertionError("非正定")
    return {**info, "sha256": digest, "left_repeated": n-unique[0],
            "right_repeated": n-unique[1], "min_eigen_m2": float(eigen.min()),
            "max_soft_reprojection_residual_px": float(err.max()),
            "median_abs_soft_disparity_change_px": float(np.median(abs(new_d-d)))}


def audit(source, full, hard, folder):
    args = z.inputs(source, full, hard)
    return {"fields": {m: verify(folder / f"R354_{m}.npz", args, m) for m in z.MODES},
            "fault": diagnose(), "python": platform.python_version(), "numpy": np.__version__,
            "source_sha256": z.b.SOURCE, "r352_sha256": {
                name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name, path in (("hard", hard), ("full", full))}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "full", "hard", "folder"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    print(json.dumps(audit(**vars(args)), allow_nan=False, indent=2, sort_keys=True))
