"""独立解析本次固定三阶 SH、little endian、全 float32 单元素 PLY。"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import need, sha

FIELDS = ("x y z nx ny nz".split()+[f"f_dc_{k}" for k in range(3)]
          +[f"f_rest_{k}" for k in range(45)]+["opacity"]
          +[f"scale_{k}" for k in range(3)]+[f"rot_{k}" for k in range(4)])


def read_ply(path):
    with Path(path).open("rb") as f:
        def line():
            return f.readline(160).decode("ascii").strip()
        need(line() == "ply" and line() == "format binary_little_endian 1.0", "format")
        kind, what, size = line().split()
        n = int(size)
        need((kind, what) == ("element", "vertex") and 0 < n <= 2000000, "count")
        for k in FIELDS:
            need(line() == "property float "+k, "field "+k)
        need(line() == "end_header", "tail")
        offset = f.tell()
    need(Path(path).stat().st_size == offset+n*4*len(FIELDS), "size")
    return np.memmap(path, dtype="<f4", mode="r", offset=offset, shape=(n, len(FIELDS)))


def decode(rows):
    """返回中心、半轴、一致右手旋转、协方差、透明度和 RGB 各 16 个 SH 系数。"""
    a = np.asarray(rows, float)
    need(a.ndim == 2 and a.shape[1] == 62 and np.isfinite(a).all(), "nonfinite/shape")
    q = a[:, 58:62]
    norm = np.linalg.norm(q, axis=1)
    need((norm > 1.e-12).all(), "quaternion")
    w, x, y, z = (q/norm[:, None]).T
    r = np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                  2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                  2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=1).reshape(-1, 3, 3)
    need(np.allclose(np.linalg.det(r), 1, atol=1e-11, rtol=0), "rotation")
    with np.errstate(over="raise", invalid="raise"):
        scales = np.exp(a[:, 55:58])
        root = r*scales[:, None, :]
        cov = root @ root.transpose(0, 2, 1)
    opacity = np.exp(-np.logaddexp(0, -a[:, 54]))
    need((scales > 0).all() and np.isfinite(cov).all() and
         (np.linalg.eigvalsh(cov)[:, 0] > 0).all(), "SPD")
    sh = np.concatenate((a[:, 6:9, None], a[:, 9:54].reshape(-1, 3, 15)), axis=2)
    return a[:, :3], scales, r, cov, opacity, sh


def summary(path):
    a = read_ply(path)
    quant = {}
    for k in range(0, len(a), 4096):
        xyz, axes, rotation, cov, opacity, sh = decode(a[k:k+4096])
        spectrum = np.linalg.eigvalsh(cov)
        data = dict(z_m=xyz[:, 2], axis_min_m=axes.min(1), axis_max_m=axes.max(1),
                    anisotropy=axes.max(1)/axes.min(1), eig_min_m2=spectrum[:, 0],
                    eig_max_m2=spectrum[:, -1], opacity=opacity,
                    sin_half_rotation=np.linalg.norm(a[k:k+4096, 59:], axis=1) /
                    np.linalg.norm(a[k:k+4096, 58:], axis=1),
                    sh_ac_norm=np.linalg.norm(sh[:, :, 1:], axis=(1, 2)))
        for name, col in data.items():
            quant.setdefault(name, []).append(col.copy())
    return dict(n=len(a), sha256=sha(path), min_median_max={
        name: np.quantile(np.concatenate(cols), [0., .5, 1.]).tolist() for name, cols in quant.items()})


if __name__ == "__main__":
    import json
    print(json.dumps(summary(Path(sys.argv[1])), allow_nan=False, indent=1))
