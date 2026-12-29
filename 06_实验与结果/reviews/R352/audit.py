"""重算原始代价及两个输出，核对几何、子集与右像点复用。"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform

from test_early import e, nine, GOLD
from test_birth import rotations, linked_covariance
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


def inspect(path, field, p, mask):
    with np.load(path, allow_pickle=False) as saved:
        if set(saved) != {"xyz", "quat", "scale", "gray", "alpha"}:
            raise AssertionError("字段")
        for key, expected in field.items():
            a = saved[key]
            if a.dtype != np.float32 or not np.isfinite(a).all():
                raise AssertionError(key)
            assert_array_equal(a, expected)
    stream = BytesIO()
    np.savez(stream, **field)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != hashlib.sha256(stream.getvalue()).hexdigest():
        raise AssertionError("未能按字节复现")
    xyz = field["xyz"].astype(float)
    q, s = field["quat"].astype(float), field["scale"].astype(float)
    u, v, d, g = [p[k][mask] for k in ("u", "v", "d", "slope2")]
    if (not 0 < len(u) <= 53424 or (s <= 0).any() or (xyz[:, 2] <= 0).any()
            or len(np.unique(u+v*1281)) != len(u) or d.min() < 64 or d.max() > 367):
        raise AssertionError("无效的椭球或锚点")
    assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-7, rtol=0)
    x, y, z = xyz.T
    actual = np.array([e.base.F*x/z + e.base.CX, e.base.F*y/z + e.base.CY,
                       e.base.F*(x-e.base.B)/z + e.base.CX])
    target = np.array([u, v, u-d])
    assert_allclose(actual, target, atol=1e-4, rtol=0)
    factors = linked_covariance(xyz) @ (rotations(q)*s[:, None, :])
    cov = factors @ factors.transpose(0, 2, 1)
    # 由 (p,q,ε) 的联合投影独立构造四维矩。
    j = np.broadcast_to(np.array([[1., 0, 0], [0, 1, 0], [1, 0, -1], [0, 1, 0]]),
                        (len(u), 4, 3)).copy()
    j[:, 2, 1] = -g/2
    ref = (j * np.array([4., 4., 1/3])) @ j.transpose(0, 2, 1)
    assert_allclose(cov, ref, atol=1e-4, rtol=0)
    _, count = np.unique(u-d+1281*v, return_counts=True)
    return {"sha256": digest, "n": len(u),
            "max_pixel_residual": float(np.max(abs(actual-target))),
            "max_covariance_residual_px2": float(np.max(abs(cov-ref))),
            "shared_right_pixels": int((count > 1).sum()),
            "roots_at_shared_right_pixels": int(count[count > 1].sum())}


def audit(source, full, hard):
    pair = e.base.load(source)
    p, info = e.anchors(pair)
    all_field = e.export(pair, p)
    strong = e.export(pair, p, soft=False)
    selected = p["tier"] > 0
    subset = p["tier"][selected] == 1
    for k in strong:
        assert_array_equal(all_field[k][subset], strong[k])
    assert_array_equal(all_field["alpha"][~subset], np.float32(.18))
    if np.any((strong["alpha"] < .25) | (strong["alpha"] > .95)):
        raise AssertionError("一级 alpha 不在规定范围")
    u, v, d = (p[k][selected] for k in ("u", "v", "d"))
    assert_array_equal(all_field["gray"], (pair[0][v, u]+pair[1][v, u-d])/2)
    k, t, _, f = e.choose(nine(), trace=True)
    return {"python": platform.python_version(), "numpy": np.__version__,
            "opencv": e.cv2.__version__, "input_sha256": e.base.SOURCE,
            "small_reference_digest": GOLD, "counts": info,
            "full": inspect(full, all_field, p, selected),
            "hard": inspect(hard, strong, p, p["tier"] == 1),
            "nine_valid_only": {"r342": e.prior.aggregate(nine()).argmin(-1)[0, :8].tolist(),
                                "ed": k[0, :8].tolist(), "tier": t[0, :8].tolist(),
                                "last_scores_d2_d8": f[0, 7, [2, 8]].tolist()}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "full", "hard"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.source, a.full, a.hard), allow_nan=False,
                     sort_keys=True, indent=2))
