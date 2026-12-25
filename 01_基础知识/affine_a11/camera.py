"""Apollo 11 四景 NAC。仅读 JSON 和 NumPy，不需 SPICE。坐标与投影均使用 float64。"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

DEFAULT = Path(__file__).with_name("coefficients.json")


def load(path=DEFAULT):
    """返回含 cameras[pid]['b'|'A']、pairs、origin_m 和 axes 的字典。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["schema"] != "a11-affine-1":
        raise ValueError("unexpected model schema")
    return data


@lru_cache(maxsize=1)
def _default():
    return load()


def _view(pid, model):
    return (_default() if model is None else model)["cameras"][pid]


def params(pid, model=None):
    """返回 b (2,) [px]、A (2,3) [px/m]，输出顺序 sample, line。"""
    cam = _view(pid, model)
    return np.asarray(cam["b"], float), np.asarray(cam["A"], float)


def features(xyz):
    """每行的二次基 [xx, xy, yy, xz, yz, zz]，长度单位 m²。"""
    x, y, z = np.moveaxis(xyz, -1, 0)
    return np.stack([x*x, x*y, y*y, x*z, y*z, z*z], axis=-1)


def correction(pid, radius_m, model=None):
    """返回指定标定半径的 Q (2,6)，单位 px/m²。"""
    key = str(int(radius_m))
    if int(key) != radius_m:
        raise ValueError("use a tabulated fit radius")
    return np.asarray(_view(pid, model)["Q"][key], dtype=float)


def project(pid, xyz, model=None, *, quadratic_radius_m=None):
    """相对 LRRR 的东、南、上 (m)，形状 (...,3) -> 原始 CDR 零基中心 (...,2)。"""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape[-1:] != (3,) or not np.isfinite(xyz).all():
        raise ValueError("expected finite (...,3) xyz")
    b, a = params(pid, model)
    uv = b + xyz @ a.T
    if quadratic_radius_m is not None:
        q = correction(pid, quadratic_radius_m, model)
        uv += features(xyz) @ q.T
    return uv


def inside(pid, uv, model=None):
    """与 NAC.inside 一致的几何边界检查。不保证 DN、遮挡或模型近似误差合格。"""
    uv = np.asarray(uv, dtype=float)
    if uv.shape[-1:] != (2,):
        raise ValueError("expected (...,2) sample,line")
    lo, hi = np.asarray(_view(pid, model)["bounds_px"])
    return ((uv >= lo) & (uv < hi)).all(axis=-1)


def choose(year, radius_m, *, abs_z_m=12, max_px=0.1, max_dz_m=0.1, guard=1.25,
           report=None):
    """按离散双目检查表筛选。返回 (方法, 表中半径)，exact 表示退回外部逐行模型。"""
    values = np.array([radius_m, abs_z_m, max_px, max_dz_m, guard], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or guard < 1:
        raise ValueError("nonnegative bounds and guard >= 1 required")
    if report is None:
        report = json.loads(DEFAULT.with_name("validation.json").read_text(encoding="utf-8"))
    pair = report["pairs"][str(year)]
    radius = next((r for r in report["radii_m"] if r >= radius_m), None)
    if radius is None or abs_z_m > report["max_abs_z_m"]:
        return "exact", None
    row = pair["checks"][str(radius)]
    # 切到最近的外层高度，非整数所处的相邻两层都包括。
    select = np.abs(report["heights_m"]) <= np.ceil(abs_z_m)
    for method in ("affine", "quadratic"):
        test = row[method]
        images = [report["views"][p]["checks"][str(radius)][method] for p in pair["pids"]]
        uv_err = max(np.max(np.asarray(view["max_px_by_z"])[select]) for view in images)
        z_err = np.max(np.asarray(test["max_abs_dz_m_by_z"])[select])
        if test["n_inside"] == row["n"] and guard*uv_err <= max_px and guard*z_err <= max_dz_m:
            return method, radius
    return "exact", None
