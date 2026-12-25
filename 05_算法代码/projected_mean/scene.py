"""PT05 人工几何，长度 m，像面 px，方位角 rad。"""

from dataclasses import dataclass

import numpy as np

from projected import geometry, product


S, H = .65, 12.
R = np.sqrt(1. + S*S)
F = H * R**2
E = np.array([np.cos(.57), np.sin(.57)])
B = np.array([-E[1], E[0]])
BASE, SLOPE = np.array([.07, -.04]), np.array([.45, -.32])
A, C, D = np.array([.9, .65]), np.array([.5, -1.15]), np.array([.7, .61])
K, L = np.array([1.2, -.7]), np.array([.45, 1.6])


def material(xy, sigma=0., jets=False):
    """解析全平面地面卷积，或同时返回梯度和 Laplace 算子。"""
    a = xy @ K + .3
    b = xy @ L - .2
    u = .18 * np.exp(-.5 * (K @ K) * sigma**2)
    v = .12 * np.exp(-.5 * (L @ L) * sigma**2)
    c = .52 + u * np.sin(a) + v * np.cos(b)
    if not jets:
        return c
    grad = (u * np.cos(a))[..., None] * K - (v * np.sin(b))[..., None] * L
    lap = -(K @ K) * u * np.sin(a) - (L @ L) * v * np.cos(b)
    return c, grad, lap


@dataclass(frozen=True)
class Scene:
    camera: str
    terrain: str
    mode: str

    def __post_init__(self):
        if (self.camera not in ("persp", "affine")
                or self.terrain not in ("plane", "curve")
                or self.mode not in ("lift", "slope", "mixed")):
            raise ValueError("unknown scene")

    def surface(self, xy, t, jets=True):
        slope = BASE if self.mode == "lift" else BASE + t * SLOPE
        h = xy @ slope + (0. if self.mode == "slope" else t)
        if jets:
            dtype = np.result_type(h, float)
            grad = np.broadcast_to(slope, xy.shape).astype(dtype, copy=True)
            curv = np.zeros((*xy.shape, 2), dtype=dtype)
        if self.terrain == "curve":
            a, b = xy @ A, xy @ C
            h += .21 * np.sin(a) + .10 * (np.cos(b) - 1.)
            if jets:
                grad += .21 * np.cos(a)[:, None] * A - .10 * np.sin(b)[:, None] * C
                curv -= .21 * np.sin(a)[:, None, None] * np.outer(A, A)
                curv -= .10 * np.cos(b)[:, None, None] * np.outer(C, C)
        if self.mode == "mixed":
            d = xy @ D
            h += .21 * t * (np.cos(d) - 1.)
            if jets:
                grad -= .21 * t * np.sin(d)[:, None] * D
                curv -= .21 * t * np.cos(d)[:, None, None] * np.outer(D, D)
        return (h, grad, curv) if jets else h

    def project(self, xy, t, jets=True):
        result = self.surface(xy, t, jets)
        if jets:
            h, grad, curv = result
        else:
            h = result
        u, v = xy @ E, xy @ B
        n = np.stack((u + S * h, R * v), axis=-1)
        if jets:
            j = np.stack((E + S * grad, np.broadcast_to(R * B, grad.shape)), axis=1)
            k = np.stack((S * curv, np.zeros_like(curv)), axis=1)
        if self.camera == "affine":
            return (n, j, k) if jets else n
        depth = F + S * u - h
        if (depth.real <= 0).any():
            raise ValueError("behind camera")
        p = F * n / depth[:, None]
        if not jets:
            return p
        dd = S * E - grad
        j = (F * j - p[:, :, None] * dd[:, None, :]) / depth[:, None, None]
        term = j[:, :, :, None] * dd[:, None, None, :]
        k = (F * k + p[:, :, None, None] * curv[:, None]
             - term - term.swapaxes(-1, -2)) / depth[:, None, None, None]
        return p, j, k

    def hit(self, q, t=0.):
        """由射线方向解一个标量高程根，独立于投影导数和核。"""
        u, v = q
        if self.camera == "affine":
            d = S * E
            base = u * E + (v / R) * B
        else:
            d = ((S + u / F) * E + (R * v / F) * B) / (1. - S * u / F)
            base = H * (d - S * E)
        z = 0.
        for _ in range(7):
            h, grad, _ = self.surface((base - z * d)[None], t)
            z += (h[0] - z) / (1. + grad[0] @ d)
        x = base - z * d
        if (np.abs(x.real) >= 4.).any():
            raise ValueError("outside working patch")
        return x

    def truth(self, q, sigma, t):
        x = self.hit(q, t)
        return material(x, sigma), material(x)

    def coefficient(self, q, t):
        """误差二阶项。交点随 t 移动。"""
        x = self.hit(q, t)
        _, j, k = self.project(x[None], t)
        _, inv, lap, dlog = geometry(j[0], k[0])
        a = product(inv, lap)
        _, grad, lc = material(x, jets=True)
        d, zero = dlog @ grad, 0.
        return ({"peak": a @ grad + d, "lap": d, "cub": d, "mass": zero,
                 "tilt": zero, "ray": zero}, .5 * lc)
