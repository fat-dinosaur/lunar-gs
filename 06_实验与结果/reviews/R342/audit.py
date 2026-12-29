"""只重放初值生成，检查导出和候选变化。无几何评价输入。"""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import platform

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2
import numpy as np

import birth2 as b
from test_birth import verify_field  # R329 的独立四元数、相机与联合矩复算


def reload_field(path, field, pair, p):
    with np.load(path, allow_pickle=False) as z:
        for key, array in field.items():
            np.testing.assert_array_equal(z[key], array)
        errors = verify_field(z, pair, p)
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    buf = BytesIO()
    np.savez(buf, **field)
    if digest != hashlib.sha256(buf.getvalue()).hexdigest():
        raise AssertionError("文件未能按字节复现")
    ratio = field["scale"][:, 0] / field["scale"][:, 2]
    return dict(sha256=digest, median_axis_ratio=float(np.median(ratio)),
                axis_ratio_gt50=int((ratio > 50).sum()), **errors)


def paired(paths, local):
    for key in ("u", "v"):
        np.testing.assert_array_equal(paths[key], local[key])
    np.testing.assert_array_equal(paths["d"] > 0, local["d"] > 0)
    distance = np.abs(paths["d"] - local["d"])
    p, q = paths["keep"], local["keep"]
    both = p & q
    # 保留且中心相同的射线也可能因路径峰差改变初始透明度。
    same = both & (distance == 0)
    alpha_delta = .45 * (paths["gap"][same] - local["gap"][same])
    result = {"same_d_both": {
        "n": int(same.sum()),
        "changed_alpha_gt1e-6": int((np.abs(alpha_delta) > 1e-6).sum()),
        "median_delta_alpha": float(np.median(alpha_delta)) if same.any() else None,
    }}
    for name, group in (
        ("raw", paths["d"] > 0), ("both", both),
        ("paths_only", p & ~q), ("local_only", q & ~p), ("neither", ~q & ~p),
    ):
        result[name] = {
            "n": int(group.sum()),
            "changed_d": int((group & (distance > 0)).sum()),
            "changed_d_ge4": int((group & (distance >= 4)).sum()),
            "changed_slope": int((group & (paths["slope2"] != local["slope2"])).sum()),
        }
    return result


def replay(input_path, main_path, local_path):
    pair = b.base.load(input_path)
    table = {"input_sha256": b.base.SOURCE, "python": platform.python_version(),
             "numpy": np.__version__, "opencv": cv2.__version__}
    old, old_picks, _ = b.base.initialize(pair)
    local, p_local, counts = b.initialize(pair, "local")
    for key in old:
        np.testing.assert_array_equal(local[key], old[key])
    for key in old_picks:
        np.testing.assert_array_equal(p_local[key], old_picks[key])
    table["local"] = {**counts, **reload_field(local_path, local, pair, p_local)}
    field, p, counts = b.initialize(pair)
    table["paths"] = {**counts, **reload_field(main_path, field, pair, p)}
    table["comparison"] = paired(p, p_local)
    for mode in ("local", "paths"):
        row = table[mode]
        total = sum(row[k] for k in (
            "no_support", "no_distant_rival", "weak_texture", "high_cost", "ambiguous",
            "reverse_conflict", "reverse_ambiguous", "accepted"))
        if total != row["anchors"]:
            raise AssertionError("拒判与保留计数不闭合")
    return table


if __name__ == "__main__":
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input_npz", "paths_npz", "local_npz"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.input_npz, args.paths_npz, args.local_npz),
                     allow_nan=False, indent=2, sort_keys=True))
