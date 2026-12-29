"""将 R330 的原序 PLY 与谱系转成米制椭球和两眼方向灰度。仅支持本轮 0/1 阶。"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field import decode, read_ply
from common import need, sha


def _gray(rgb):
    # 逐高斯逐通道截断，再做算术平均。不是合成完成后的像素亮度。
    return np.clip(rgb, 0, 1).mean(axis=1)


def _convert_block(rows, degree):
    xyz, scale, _, _, alpha, sh = decode(rows)
    q = np.asarray(rows[:, 58:62], dtype=np.float64)
    quat = q / np.linalg.norm(q, axis=1, keepdims=True)
    rgb = 0.5 + 0.28209479177387814 * sh[:, :, 0]
    block = dict(xyz=xyz, scale=scale, quat=quat, alpha=alpha, gray=_gray(rgb))
    for eye, x0 in (("left", 0.), ("right", 0.30156027102057065)):
        if not degree:
            block["gray_" + eye] = block["gray"]
            continue
        ray = xyz - np.array([x0, 0., 0.])
        length = np.linalg.norm(ray, axis=1)
        need(np.all(length > 0), "undefined SH direction")
        x, y, z = (ray / length[:, None]).T
        basis = 0.4886025119029199 * np.stack((-y, z, -x), axis=1)
        block["gray_" + eye] = _gray(rgb + np.einsum("nck,nk->nc", sh[:, :, 1:4], basis))
    return block


def _validate(path, data):
    with np.load(path, allow_pickle=False) as archive:
        need(sorted(archive.files) == sorted(data), "keys " + path.name)
        for key, expected in data.items():
            actual = archive[key]
            need(actual.dtype == expected.dtype and np.array_equal(actual, expected),
                 "changed " + path.name + " " + key)


def _difference(a, b):
    delta = a.astype(np.float64) - b
    return dict(mean=float(delta.mean()), mae=float(np.abs(delta).mean()),
                max_abs=float(np.abs(delta).max()))


def convert(model: Path, step: int) -> dict:
    """按 PLY 行序配对同一时点的谱系。已有两份输出时只核对，不覆盖。"""
    need(type(step) is int and 0 <= step < 2000, "step requires degree 0 or 1")
    degree = int(step >= 1000)
    model = Path(model)
    ply = model / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"
    lineage = model / f"lineage_{step}.npz"
    field_file, eyes_file = model / f"field_{step}.npz", model / f"eyes_{step}.npz"
    need(field_file.exists() == eyes_file.exists(), "partial existing output")
    rows = read_ply(ply)
    n = len(rows)
    with np.load(lineage, allow_pickle=False) as archive:
        trace = {key: archive[key] for key in ("id", "parent", "born")}
    need(all(a.dtype == np.int64 and a.shape == (n,) for a in trace.values()), "lineage type/count")
    idx, parent, born = trace["id"], trace["parent"], trace["born"]
    need(np.all(idx >= 0) and len(np.unique(idx)) == n, "lineage id")
    need(np.all((born >= 0) & (born <= step)) and np.all(parent >= -1)
         and np.array_equal(born == 0, parent == -1) and np.all(idx != parent), "lineage origin")
    data = {}
    for start in range(0, n, 4096):
        sl = slice(start, start + 4096)
        for key, a in _convert_block(rows[sl], degree).items():
            if key not in data:
                data[key] = np.empty((n,) + a.shape[1:], dtype=np.float32)
            with np.errstate(over="raise", invalid="raise"):
                data[key][sl] = a
    del rows
    need(np.all(data["scale"] > 0), "float32 scale underflow")
    eyes = {k: data.pop(k) for k in ("gray_left", "gray_right")}
    data.update(trace)
    for path, content in ((field_file, data), (eyes_file, eyes)):
        if not path.exists():
            with path.open("xb") as stream:
                np.savez_compressed(stream, **content)
        _validate(path, content)
    left, right = eyes["gray_left"], eyes["gray_right"]
    return dict(step=step, n=n, sh_degree=degree,
                ply_sha256=sha(ply), lineage_sha256=sha(lineage),
                field_sha256=sha(field_file), eyes_sha256=sha(eyes_file),
                left_minus_dc=_difference(left, data["gray"]),
                right_minus_dc=_difference(right, data["gray"]),
                left_minus_right=_difference(left, right))


if __name__ == "__main__":
    import json
    print(json.dumps(convert(Path(sys.argv[1]), int(sys.argv[2])), allow_nan=False, indent=2))
