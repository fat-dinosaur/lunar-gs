"""R334 人工场格式反例。run(check_field) 只接收待审回调，直接执行仅自测生成器。"""

from io import BytesIO
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings
from zipfile import ZipFile

import numpy as np


_TEMP = Path(__file__).resolve().parents[4] / "local" / "R334" / "negative"


def _cases():
    """依次给出样例名、预期是否合法、是否初始场、字段字典。"""
    a = dict(
        xyz=np.array([[0., -0.3, 8.], [-0.1, 0., 9.]]),
        scale=np.array([[0.01, 0.02, 0.03], [0.02, 0.02, 0.02]]),
        quat=np.array([[0.6, 0., 0., 0.8], [-0.6, 0., 0., -0.8]]),
        alpha=np.array([0., 1.]), gray=np.array([1., 0.]),
        id=np.array([47, 0]), parent=np.array([-1, -1]), born=np.array([0, 0]),
    )
    yield "initial", True, True, a
    yield "single", True, False, {k: v[:1] for k, v in a.items()}
    yield "narrow", True, True, {
        k: v.astype(np.float32 if v.dtype.kind == "f" else np.int32) for k, v in a.items()
    }
    yield "wide_id", True, False, dict(a, id=np.array([2**53, 2**53+1], dtype=np.int64))
    for p in (47, 93):
        child = dict(a, parent=np.array([-1, p]), born=np.array([0, 2]))
        yield f"child_{p}", True, False, child
        yield f"child_{p}_as_initial", False, True, child
    yield "empty", False, False, {k: v[:0] for k, v in a.items()}
    yield "duplicate_member", False, False, a
    for k, v in a.items():
        yield f"missing_{k}", False, False, {j: w for j, w in a.items() if j != k}
        yield f"short_{k}", False, False, {**a, k: v[:1]}
        bad_shape = v[:, None] if v.ndim == 1 else v[:, :-1]
        yield f"shape_{k}", False, False, {**a, k: bad_shape}
        if v.dtype.kind == "f":
            # 取值在域内，单独考整数存储是否被错误接受。
            integer = np.ones_like(v, dtype=np.int64)
            if k == "quat":
                integer[:, 1:] = 0
            yield f"int_{k}", False, False, {**a, k: integer}
            for x in (np.nan, np.inf, -np.inf):
                w = v.copy()
                w.flat[-1] = x
                yield f"{k}_{x}", False, False, {**a, k: w}
        else:
            yield f"float_{k}", False, False, {**a, k: v.astype(float)}
            yield f"bool_{k}", False, False, {**a, k: v.astype(bool)}

    def replace(k, value):
        w = a[k].copy()
        w[-1] = value
        return {**a, k: w}

    for z in (0., -1.):
        yield f"depth_{z}", False, False, replace("xyz", [0., 0., z])
        for axis in range(3):
            s = [0.01] * 3
            s[axis] = z
            yield f"axis_{axis}_{z}", False, False, replace("scale", s)
    for k in ("alpha", "gray"):
        for x in (-1e-8, 1.00000001):
            yield f"{k}_{x}", False, False, replace(k, x)
    for d in (-1., -12e-6, -8e-6, 8e-6, 12e-6):
        yield f"quat_{d}", abs(d) < 1e-5, False, replace("quat", [1.+d, 0., 0., 0.])
    for k, x in (("id", -1), ("id", 47), ("born", -1), ("parent", -2), ("parent", 0)):
        yield f"{k}_{x}", False, False, replace(k, x)


def run(check_field):
    """正例必须返回 {'ok': True}，负例返回 {'ok': False} 或抛 ValueError。"""
    _TEMP.mkdir(parents=True, exist_ok=True)
    counts = {"valid": 0, "invalid": 0}
    failures = []
    with TemporaryDirectory(dir=_TEMP) as work:
        for index, (name, expected, initial, data) in enumerate(_cases()):
            path = Path(work) / f"{index}.npz"
            np.savez_compressed(path, **data)
            if name == "duplicate_member":
                # 两份均合法且字节相同，拒绝理由只能是字段名重复。
                with ZipFile(path, "a") as archive, warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Duplicate name: .*")
                    archive.writestr("gray.npy", archive.read("gray.npy"))
            try:
                result = check_field(path, initial=initial)
            except ValueError as exc:
                if expected:
                    failures.append(f"{name} 误拒绝 {exc}")
            else:
                if not isinstance(result, dict) or result.get("ok") is not expected:
                    failures.append(f"{name} 预期 ok={expected}")
            counts["valid" if expected else "invalid"] += 1
    if failures:
        raise AssertionError("\n".join(failures))
    return counts


def _selfcheck(path, initial=False):
    """按 ZIP 成员逐一解码、逐点检查，仅用于验证本文件的样例标签。"""
    shape = dict(xyz=(3,), scale=(3,), quat=(4,), alpha=(), gray=(), id=(), parent=(), born=())
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(k + ".npy" for k in shape):
            raise ValueError("成员表")
        a = {k: np.load(BytesIO(archive.read(k + ".npy")), allow_pickle=False) for k in shape}
    n = len(a["xyz"])
    for k, tail in shape.items():
        kind = "iu" if k in ("id", "parent", "born") else "f"
        if not n or a[k].shape != (n, *tail) or a[k].dtype.kind not in kind or not np.isfinite(a[k]).all():
            return {"ok": False}
    seen = set()
    for i in range(n):
        j, p = int(a["id"][i]), int(a["parent"][i])
        if (j in seen or j < 0 or p == j or p < -1 or initial and p != -1 or a["born"][i] < 0
                or a["xyz"][i, 2] <= 0 or min(a["scale"][i]) <= 0
                or abs(hypot(*a["quat"][i]) - 1.) > 1e-5
                or any(not 0 <= a[k][i] <= 1 for k in ("alpha", "gray"))):
            return {"ok": False}
        seen.add(j)
    return {"ok": True}


if __name__ == "__main__":
    print(run(_selfcheck))
