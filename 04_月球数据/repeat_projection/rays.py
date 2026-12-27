"""NAC 零基原生行列 → MOON_ME_DE421 射线与同心参考球面。仅需批量相机位姿。"""
from typing import NamedTuple

import numpy as np

_BLOCK = 16384
_R = 1737400.


class RayBatch(NamedTuple):
    origin: np.ndarray
    direction: np.ndarray
    valid: np.ndarray


def _broadcast(*values):
    return np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in values))


def _rows(camera, arrays):
    """仅把有效的行中心传给 pose。按 C 序分块，避免展平广播视图产生大副本。"""
    lo, hi = camera.span
    for start in range(0, arrays[0].size, _BLOCK):
        u, v, *h = (a.flat[start:start + _BLOCK] for a in arrays)
        ok = ((u >= lo - .5) & (u < hi - .5) & (v >= -.5) & (v < camera.nl - .5))
        if h:
            ok &= np.abs(h[0]) <= 11000.
        i = np.flatnonzero(ok)
        if not i.size:
            continue
        c, rot = camera.pose(v[i])
        yd = camera.pitch * (u[i] + 1. - camera.bore)
        yu = yd / (1. + camera.k * yd * yd)
        # 与 NAC.ray 相同，旋转的列为相机基轴在月固系的方向。
        d = yu[:, None] * rot[:, :, 1] + camera.f * rot[:, :, 2]
        norm = np.linalg.norm(d, axis=1)
        good = np.isfinite(c).all(axis=1) & np.isfinite(norm) & (norm > 0.)
        i = i[good]
        yield start + i, c[good], d[good] / norm[good, None], h[0][i] if h else None


def rays(camera, sample, line) -> RayBatch:
    """广播输入，返回 (..., 3) 原点 (m)、单位方向和 (...) 有效掩膜。

    仅在科学列和行的半开半像素边界内有效。无效项的两个三维向量均为 NaN。
    """
    uv = _broadcast(sample, line)
    origin = np.full((uv[0].size, 3), np.nan)
    direction = np.full_like(origin, np.nan)
    valid = np.zeros(len(origin), dtype=bool)
    for i, c, d, _ in _rows(camera, uv):
        origin[i], direction[i], valid[i] = c, d, True
    shape = uv[0].shape
    return RayBatch(origin.reshape(shape + (3,)), direction.reshape(shape + (3,)),
                    valid.reshape(shape))


def intersect(camera, sample, line, height=0.):
    """返回 (xyz_m, valid)，半径为 1737400 m 加广播高度，限 ±11000 m。

    只取球外观测者的正向近交点。无交、切线及数值上无法分辨的近切线返回 NaN、False。
    """
    uvh = _broadcast(sample, line, height)
    xyz = np.full((uvh[0].size, 3), np.nan)
    valid = np.zeros(len(xyz), dtype=bool)
    for i, c, d, h in _rows(camera, uvh):
        a = np.einsum("ij,ij->i", d, d)
        b = np.einsum("ij,ij->i", c, d)
        c2 = np.einsum("ij,ij->i", c, c)
        q = c2 - (_R + h)**2
        disc = b*b - a*q
        good = (q > 0.) & (b < 0.) & (disc > 32. * np.finfo(float).eps * c2)
        # 将近根 (-b - sqrt(disc)) / a 有理化，避免相近项相减。
        t = q[good] / (-b[good] + np.sqrt(disc[good]))
        xyz[i[good]] = c[good] + t[:, None] * d[good]
        valid[i[good]] = True
    shape = uvh[0].shape
    return xyz.reshape(shape + (3,)), valid.reshape(shape)
