"""有限相机误差下的同光检验。输入只含首图设计信息、预设相机、噪声和先验。"""

import os
from dataclasses import dataclass
from itertools import product

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
from scipy.special import ndtr, ndtri

K, L = 1.35, 1.65
PITCH = 0.5
SHAPES = ((0.0, 0.0, 2.0), (-0.3, 0.15, 1.8), (0.3, -0.15, 2.2))  # cx, cy, width in m
ALPHA, GAMMA = 0.05, 0.002
Z = ndtri(1 - (ALPHA - GAMMA))
ROUND = 1.0e-10  # 双精度下人为留量，不是机器区间证明
CX, CY = (t.ravel() for t in np.meshgrid(*([np.arange(-12, 13) * PITCH] * 2)))
OFF = np.array(list(product([-0.25 * PITCH, 0.25 * PITCH], repeat=2)))
X, Y = ((c[:, None] + a).ravel()[None, :] for c, a in zip((CX, CY), OFF.T))
R = np.hypot(X, Y).max()


@dataclass(frozen=True)
class Camera:
    angle: float = 4.0  # degrees
    azimuth: float = 0.0  # degrees
    shift: float = 0.08  # m per axis
    roll: float = 0.004  # rad
    tangent: float = 0.00175  # independent component errors
    gain: float = 0.004
    bias: float = 0.003
    lo: float = 0.16  # m
    hi: float = 0.20
    center_pad: float = 0.0  # m, Euclidean radius around each template
    width_pad: float = 0.0  # m
    eps: float = 0.0  # absolute pointwise residual on the appearance
    warp: float = 0.0  # m, 2-norm per subpoint after rigid registration
    ref: float = 0.009
    new: float = 0.013
    cuts: tuple = (8, 8, 4, 2, 1)  # subdivisions, not nodes

    def __post_init__(self):
        assert 0 < self.lo <= self.hi and self.ref > 0 and self.new > 0
        assert (
            min(
                self.shift,
                self.roll,
                self.tangent,
                self.gain,
                self.bias,
                self.center_pad,
                self.width_pad,
                self.eps,
                self.warp,
            )
            >= 0
        )
        assert self.width_pad < min(s[2] for s in SHAPES) and self.gain < 1
        assert len(self.cuts) == 5 and min(self.cuts) > 0

    def view(self):
        az = np.deg2rad(self.azimuth)
        return np.tan(np.deg2rad(self.angle)) * np.array([np.cos(az), np.sin(az)])

    def limits(self, pit):
        v = np.array([self.shift, self.shift, self.roll])
        a = np.array([self.lo, self.hi])[:, None, None]
        t = self.view() + np.array([[-1.0], [1.0]]) * self.tangent
        d = (a * t).reshape(-1, 2) * pit
        return np.r_[-v, d.min(axis=0)], np.r_[v, d.max(axis=0)]

    def sigma(self):
        return np.sqrt(2 * self.ref**2 + self.new**2)


def columns(x, y):
    return np.ones_like(x), np.sin(K * x), np.cos(K * x), np.sin(L * y), np.cos(L * y)


def pixels(z):
    return z.reshape(-1, len(OFF)).mean(axis=1)


P = np.column_stack([pixels(z) for z in columns(X, Y)])
C = np.linalg.pinv(P)
assert np.linalg.matrix_rank(P) == 5


def confidence(guide, c, direct=False):
    """系数置信盒、域上谐波项梯度和 Hessian 范数界。"""
    est = C @ guide
    noise = c.ref if direct else np.sqrt(2) * c.ref
    rad = (
        ndtri(1 - GAMMA / 10) * noise * np.linalg.norm(C, axis=1)
        + c.eps * np.abs(C).sum(axis=1)
        + ROUND
    )
    return coefficient_box(est, rad)


def coefficient_box(est, rad):
    assert np.all(rad >= 0)
    s = np.abs(est) + rad
    ax, ay = np.hypot(*s[1:3]), np.hypot(*s[3:])
    return est, rad, np.hypot(K * ax, L * ay), max(K * K * ax, L * L * ay)


def inverse(nodes, shape, field=None):
    """每行 (px,py,roll,dx,dy)，所有子点求 u + d f(u) = R x + p。"""
    px, py, r, dx, dy = nodes.T[:, :, None]
    a, b = np.cos(r), np.sin(r)
    qx, qy = a * X - b * Y + px, b * X + a * Y + py
    if field is not None:
        qx, qy = qx + field[0], qy + field[1]
    if shape is None:
        assert not np.any(dx) and not np.any(dy)
        return qx, qy, 0.0
    cx, cy, width = shape
    assert np.hypot(dx, dy).max() * np.exp(-0.5) / width < 1
    # 在直线 q - d*z 上迭代标量 z，再代回原二维方程复核。
    tx, ty = qx - cx, qy - cy
    A = -0.5 / width**2 * (tx**2 + ty**2)
    B = (tx * dx + ty * dy) / width**2
    H = -0.5 / width**2 * (dx**2 + dy**2)
    z = np.exp(A)
    size = np.hypot(dx, dy).max()
    for _ in range(32):
        new = np.exp(A + z * (B + H * z))
        if np.max(np.abs(new - z)) * size < 8.0e-13:
            u, v = qx - dx * new, qy - dy * new
            f = np.exp(-0.5 / width**2 * ((u - cx) ** 2 + (v - cy) ** 2))
            res = float(np.sqrt(((u - qx) + dx * f) ** 2 + ((v - qy) + dy * f) ** 2).max())
            if res <= 1.0e-12:
                return u, v, res
        z = new
    raise ArithmeticError("inverse did not converge")


def image(theta, node, shape, field=None):
    x, y, _ = inverse(np.asarray(node).reshape(1, 5), shape, field)
    return pixels(sum(a * z for a, z in zip(theta, columns(x, y))))


def orthogonal(w, space):
    u, s, _ = np.linalg.svd(space, full_matrices=False)
    q = u[:, s > s[0] * 1.0e-12]
    return w - q @ (q.T @ w)


def unit(w):
    n = np.linalg.norm(w)
    return np.zeros_like(w) if n <= 1.0e-11 else w / n


def directions(est, c):
    """构造两个备选。投影只影响选方向，干扰预算仍逐个算有限变换。"""
    node = np.r_[np.zeros(3), c.lo * c.view()]
    delta = np.mean([image(est, node, s) for s in SHAPES], axis=0) - P @ est
    fx = K * (est[1] * np.cos(K * X) - est[2] * np.sin(K * X))
    fy = L * (est[3] * np.cos(L * Y) - est[4] * np.sin(L * Y))
    roll = pixels(-Y * fx + X * fy)
    local = np.column_stack((P @ est, np.ones(len(P)), pixels(fx), pixels(fy), roll))
    nominal = np.array(
        [
            np.linalg.norm(delta),
            np.linalg.norm(orthogonal(delta, local[:, :2])),
            np.linalg.norm(orthogonal(delta, local)),
        ]
    )
    return np.stack((unit(delta), unit(orthogonal(delta, np.column_stack((P, roll)))))), nominal


def lattice(c, pit):
    lo, hi = c.limits(pit)
    cuts = np.asarray(c.cuts)
    axes = [np.linspace(x, y, n + 1 if x != y else 1) for x, y, n in zip(lo, hi, cuts)]
    return (
        np.array(list(product(*axes))),
        (hi - lo) / cuts,
        np.linalg.norm(np.maximum(abs(lo[3:]), abs(hi[3:]))),
    )


def pads(c, shape, dmax, step, grad, hess):
    """各项均按单位 ||w||_1 返回。不能在节点取极值后再假设包络光滑。"""
    m = h = df = 0.0
    if shape is not None:
        width = shape[2] - c.width_pad
        m, h = np.exp(-0.5) / width, 1 / width**2
        df = min(1.0, m * c.center_pad + 2 * c.width_pad / (np.e * width))
    kappa = 1 - dmax * m
    if not kappa > 0:
        raise ValueError("no contraction guarantee")
    e = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    speed = (np.array([1.0, 1.0, R, 0.0, 0.0]) + e) / kappa
    accel = (np.array([0.0, 0.0, R, 0.0, 0.0]) + 2 * e * m * speed + dmax * h * speed**2) / kappa
    interp = (1 + c.gain) * np.dot(step**2, hess * speed**2 + grad * accel) / 8
    shape_pad = (1 + c.gain) * grad * dmax * df / kappa
    return interp, shape_pad, kappa


def support(weights, c, box, pit, direct=False):
    est, rad, grad, hess = box
    nodes, step, dmax = lattice(c, pit)
    sign = -1 if pit else 1  # max over signed scores
    l1 = np.abs(weights).sum(axis=1)
    exposure = c.bias * np.abs(weights.sum(axis=1))
    tail = ((1 if direct else 2) + c.gain) * c.eps * l1
    ws = np.repeat(weights.T, len(OFF), axis=0) / len(OFF)
    base = 0.0 if direct else weights @ P
    raw, bound = (np.full(len(weights), -np.inf) for _ in range(2))
    inter = np.zeros(len(weights))
    shape_cost, warp_cost = inter.copy(), inter.copy()
    residual = solve_cost = 0.0
    bank = SHAPES if pit else (None,)
    for shape in bank:
        interp, unc, kappa = pads(c, shape, dmax, step, grad, hess)
        best = np.full(len(weights), -np.inf)
        res = 0.0
        for i in range(0, len(nodes), 64):
            x, y, r = inverse(nodes[i : i + 64], shape)
            res = max(res, r)
            proj = np.stack([z @ ws for z in columns(x, y)], axis=-1)
            for gain in (1 - c.gain, 1 + c.gain):
                v = gain * proj - base
                maximum = sign * (v @ est) + np.abs(v) @ rad
                best = np.maximum(best, maximum.max(axis=0) + exposure)
        residual = max(residual, res)
        solve = (1 + c.gain) * grad * res / kappa
        solve_cost = max(solve_cost, solve)
        raw = np.maximum(raw, best)
        warp = (1 + c.gain) * grad * c.warp / kappa
        warp_cost = np.maximum(warp_cost, l1 * warp)
        total = best + l1 * (interp + unc + solve + warp) + tail + ROUND
        inter = np.maximum(inter, l1 * interp)
        shape_cost = np.maximum(shape_cost, l1 * unc)
        bound = np.maximum(bound, total)
    return dict(
        bound=sign * bound,
        grid=sign * raw,
        interp=inter,
        shape=shape_cost,
        tail=tail,
        warp=warp_cost,
        solve=solve_cost * l1,
        residual=residual,
        nodes=len(nodes) * len(bank),
    )


def certify(guide, c, direct=False):
    box = confidence(guide, c, direct)
    return certify_box(box, c, direct, Z)


def certify_box(box, c, direct, z):
    sigma = c.new if direct else c.sigma()
    w, nom = directions(box[0], c)
    h0, h1 = (support(w, c, box, h, direct) for h in (False, True))
    gap = h1["bound"] - h0["bound"]
    k = int(np.argmax(gap))
    active = gap[k] > 0 and np.linalg.norm(w[k]) > 0.5
    cutoff = h0["bound"][k] + z * sigma if active else np.inf
    return dict(
        box=box,
        w=w,
        nom=nom,
        h0=h0,
        h1=h1,
        gap=gap,
        k=k,
        active=bool(active),
        cutoff=cutoff,
        power=float(ndtr(gap[k] / sigma - z)) if active else 0.0,
    )
