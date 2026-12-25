"""只接收拆分后的首图、公开模板与候选元数据。所有空间量以 m 计。"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter


def grid(radius):
    axis = np.arange(-radius, radius + 1, dtype=float)
    return np.meshgrid(axis, axis)


def crop(image, pad):
    return image[pad:-pad, pad:-pad] if pad else image


@dataclass(frozen=True)
class Prior:
    grid_half_m: int
    pad_m: int
    guide_smoothing_m: float
    templates_xy_width_m: tuple


def templates(prior):
    """数组末轴为假设编号，点序与图像逐行展开相同。"""
    x, y = grid(prior.grid_half_m)
    cx, cy, width = np.asarray(prior.templates_xy_width_m).T
    dx = (x.reshape(-1, 1) - cx) / width**2
    dy = (y.reshape(-1, 1) - cy) / width**2
    f = np.exp(-0.5 * width**2 * (dx**2 + dy**2))
    return f, -f * dx, -f * dy


def project(columns, basis):
    """按列投影到干扰空间的正交补。退化时只使用可识别方向。"""
    u, singular, _ = np.linalg.svd(basis, full_matrices=False)
    q = u[:, singular > 1e-10 * singular.max()]
    return columns - q @ (q.T @ columns)


def closest(gram):
    """批量求 min w'Kw，w 非负且和为 1。只用于不超过五个模板的小问题。

    对每个单纯形面求其仿射包的最近点。若面上解不唯一且伪逆解在面外，
    同值的可行解（若存在）可沿零方向走到更低维的面。故枚举仍完备。
    """
    n, k, _ = gram.shape
    if k > 5:
        raise ValueError("exhaustive solver only for k <= 5")
    rows = np.arange(n)
    diagonal = np.diagonal(gram, axis1=1, axis2=2)
    ix = diagonal.argmin(axis=1)
    best = diagonal[rows, ix].copy()
    weights = np.eye(k)[ix]
    for size in range(2, k + 1):
        faces = np.array(list(combinations(range(k), size)))
        g = gram[:, faces[:, :, None], faces[:, None, :]]
        # 以面上第一个顶点为原点，求剩余差向量的最小二乘系数。
        h = g[..., 1:, 1:] - g[..., 1:, :1] - g[..., :1, 1:] + g[..., :1, :1]
        rhs = g[..., :1, :1] - g[..., 1:, :1]
        coeff = (np.linalg.pinv(h, rcond=1e-11, hermitian=True) @ rhs)[..., 0]
        w = np.concatenate((1 - coeff.sum(-1, keepdims=True), coeff), axis=-1)
        valid = (w >= -1e-9).all(axis=-1)
        w = np.maximum(w, 0)
        w /= w.sum(-1, keepdims=True)
        values = np.where(valid, np.einsum("nfi,nfij,nfj->nf", w, g, w), np.inf)
        hit = values.argmin(axis=1)
        take = values[rows, hit] < best
        best[take] = values[rows, hit][take]
        weights[take] = (w[rows, hit][take, None, :] @ np.eye(k)[faces[hit[take]]])[:, 0]
    # 最优性校验，<z_i,z*> >= ||z*||^2 对每个顶点都成立。
    products = np.einsum("nij,nj->ni", gram, weights)
    gap = best - products.min(axis=1)
    if np.any(gap > 1e-7 * np.maximum(diagonal.max(axis=1), 1e-14)):
        raise ArithmeticError("convex hull KKT residual too large")
    return np.sqrt(np.maximum(best, 0)), weights


def tangents(guide, prior):
    """生成首图导数、干扰列和几何/照明响应的四组基。"""
    pad = prior.pad_m

    def smoothed(order):
        v = gaussian_filter(guide, prior.guide_smoothing_m, order=order, mode="reflect")
        return crop(v, pad).reshape(-1, 1)

    level, gx, gy = (smoothed(d) for d in [(0, 0), (0, 1), (1, 0)])
    x, y = [v.reshape(-1, 1) for v in grid(prior.grid_half_m)]
    photometric = np.hstack((np.ones_like(level), level))
    full = np.hstack((photometric, gx, gy, -y * gx + x * gy))
    f, dx, dy = templates(prior)
    components = np.hstack((-gx * f, -gy * f, level * dx, level * dy))
    return components, photometric, full


@dataclass
class Ranking:
    scores: dict
    filters: np.ndarray
    mixture: np.ndarray
    protected_filters: np.ndarray

    def choices(self):
        return {name: int(np.argmax(score)) for name, score in self.scores.items()}


def select(guide, cameras, sun_delta, pose_free, prior: Prior):
    """每行候选给出相机水平/垂向比和太阳水平/垂向比之差。无候选影像输入。"""
    components, photo, full = tangents(guide, prior)

    def response(columns):
        tx, ty, sx, sy = np.split(columns, 4, axis=1)
        g = cameras[:, 0, None, None] * tx + cameras[:, 1, None, None] * ty
        l = sun_delta[:, 0, None, None] * sx + sun_delta[:, 1, None, None] * sy
        return g, l

    def gram(z):
        return z.transpose(0, 2, 1) @ z

    g_raw, raw_light = response(components)
    nuisance = full if pose_free else photo
    g, light = response(project(components, nuisance))
    z = g + light
    joint = gram(z)
    if pose_free:
        g_fix, l_fix = response(project(components, photo))
        fixed = gram(g_fix + l_fix)
    else:
        fixed = joint
    # 保守版本允许每个照明模板作为未知方向性反射的干扰。
    # 一次投掉 [B,L]，避免把已在 B 内的照明基的舍入误差提升为干扰方向。
    if np.any(sun_delta):
        protected = np.stack([project(gi, np.hstack((nuisance, li)))
                              for gi, li in zip(g_raw, raw_light)])
    else:
        protected = g
    lengths, w = closest(np.concatenate((joint, gram(g) + gram(light), fixed,
                                         gram(protected))))
    hull, separate, no_pose, guarded = np.split(lengths, 4)
    mixture = w[:len(z)]
    energies = np.diagonal(joint, axis1=1, axis2=2)
    scores = {
        "angle": np.arctan(np.linalg.norm(cameras, axis=1)),
        "texture": np.sqrt((g_raw**2).sum(axis=1).mean(axis=1)),
        "sun": np.linalg.norm(sun_delta, axis=1),
        "separate": separate,
        "no_pose": no_pose,
        "center": np.sqrt(energies[:, 0]),
        "vertices": np.sqrt(energies.min(axis=1)),
        "guarded": guarded,
        "hull": hull,
    }

    def direction(response, weights):
        v = np.einsum("ijk,ik->ij", response, weights)
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        return np.divide(v, norm, out=np.zeros_like(v), where=norm > 1e-10)

    return Ranking(scores, direction(z, mixture), mixture, direction(protected, w[-len(z):]))
