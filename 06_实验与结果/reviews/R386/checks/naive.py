"""R386 小场独立复核。每次从底色开始，逐颗在双眼全图重算。"""

import numpy as np


_FIELDS = ("xyz", "scale", "quat", "alpha", "gray", "id", "parent", "born")


def _covariance(quat, scale):
    """局部三轴主动旋转到左相机系，四元数按 wxyz 存储。"""
    w, x, y, z = quat / np.linalg.norm(quat)
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    rot = np.eye(3) + 2. * (w * cross + cross @ cross)
    return rot @ np.diag(scale ** 2) @ rot.T


def render(cam, state, bg=.2, cut=16.):
    """输入遵循 field.Rig 和 field.KEYS。输出 float64 的 (左/右, 行, 列)。

    整数像心，cut 是马氏距离平方上界。无穷大表示保留整图尾部。
    等价于按 (中心 z, id) 升序合成，此处反序逐层覆盖后景。
    """
    xyz, scale, quat, alpha, gray = (
        np.asarray(state[k], dtype=np.float64) for k in _FIELDS[:5]
    )
    ids = np.asarray(state["id"])
    if np.unique(ids).size != len(ids):
        raise ValueError("合成场 id 必须唯一")
    order = np.lexsort((ids, xyz[:, 2]))
    rows, cols = np.ogrid[:cam.height, :cam.width]
    image = np.full((2, cam.height, cam.width), bg, dtype=np.float64)
    for i in order[::-1]:
        cov = _covariance(quat[i], scale[i])
        x, y, z = xyz[i]
        for eye, origin in enumerate((0., cam.base)):
            ux, uy = (x - origin) / z, y / z
            dx = cols - (cam.cx + cam.fx * ux)
            dy = rows - (cam.cy + cam.fy * uy)
            jac = np.array([[cam.fx, 0., -cam.fx * ux],
                            [0., cam.fy, -cam.fy * uy]]) / z
            footprint = jac @ cov @ jac.T + .30 * np.eye(2)
            # 解 L t = (dx,dy)，其中 LLᵀ 是投影协方差。
            lower = np.linalg.cholesky(footprint)
            tx = dx / lower[0, 0]
            ty = (dy - lower[1, 0] * tx) / lower[1, 1]
            q = tx ** 2 + ty ** 2
            a = np.where(q <= cut, alpha[i] * np.exp(-.5 * q), 0.)
            image[eye] = a * gray[i] + (1. - a) * image[eye]
    return image


def verify_gain(cam, state, addition, obs, bg=.2):
    """新增一批后整图 SSE 减少量，返回 [眼, 行号 % 2]，正值表示改善。"""
    obs = np.asarray(obs, dtype=np.float64)
    if obs.shape != (2, cam.height, cam.width):
        raise ValueError("观测尺寸必须为 (2,H,W)")
    combined = {k: np.concatenate((state[k], addition[k])) for k in _FIELDS}
    before = (obs - render(cam, state, bg)) ** 2
    after = (obs - render(cam, combined, bg)) ** 2
    return np.stack([
        before[:, p::2].sum(axis=(1, 2)) - after[:, p::2].sum(axis=(1, 2))
        for p in (0, 1)
    ], axis=1)
