"""HG01 的几何模型。所有实验场景只含解析合成点，不读取地形或影像。"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORBIT = ROOT / "04_月球数据/orbit"
sys.path.insert(0, str(HERE.parent))
from affine_a11 import camera  # noqa: E402


MODEL = camera.load()
PIDS = MODEL["pairs"]["2011"] + MODEL["pairs"]["2013"]
B0 = np.array([camera.params(p)[0] for p in PIDS])
A = np.array([camera.params(p)[1] for p in PIDS])
B = A[:, :, :2]
K = np.linalg.solve(B, A[:, :, 2:])[:, :, 0]
D = K - K[0]
G = np.einsum("ijk,ik->ij", B, D)


def digest(path):
    with path.open("rb") as f:
        if path.suffix in {".py", ".json", ".csv", ".md"}:
            return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
        return hashlib.file_digest(f, "sha256").hexdigest()


def metadata(*files):
    return {str(p.relative_to(ROOT).as_posix()): digest(p)
            for p in [camera.DEFAULT, Path(camera.__file__), HERE / "protocol.md",
                      Path(__file__), *files]}


def native(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def emit(obj, target):
    s = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, default=native)
    if target:
        (HERE / target).write_text(s + "\n", encoding="utf8", newline="\n")
    else:
        print(s)


def disk(radius=16., depth=2.):
    angles = np.arange(16) * (2 * np.pi / 16)
    angles = np.tile(angles, 4)
    r = np.repeat(np.arange(1, 5) * (radius / 4), 16)
    x = np.vstack(([0., 0.], r[:, None] * np.c_[np.cos(angles), np.sin(angles)]))
    z = depth * (np.r_[0., r / radius]**2 - 1)
    return x, z


def fit(u, delta, affine=True):
    """在原影像坐标上拟合到候选影像的位移，向量分量分别以 px 最小二乘。"""
    design = np.ones((len(u), 1))
    if affine:
        design = np.column_stack((design, u - u.mean(axis=0)))
    model = np.linalg.lstsq(design, delta, rcond=None)[0]
    return delta - design @ model, model


def measurement(residual):
    rms = np.sqrt((residual**2).mean(axis=0))
    norms = np.linalg.norm(residual, axis=1)
    return dict(rms_col_line_px=rms, max_norm_px=norms.max(),
                rms_norm_px=np.linalg.norm(rms))
