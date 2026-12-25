"""二维、单面、无透明度的归一投影核。仅依赖 NumPy。"""

import numpy as np


def product(m, v):
    return np.einsum("...ij,...j->...i", m, v)


def geometry(j, hess):
    """J[a,i] = P_a,i，K[a,i,k] = P_a,ik。允许反向但非奇异的局部映射。"""
    j = np.asarray(j)
    hess = np.asarray(hess)
    if j.shape[-2:] != (2, 2) or hess.shape != (*j.shape, 2):
        raise ValueError("wrong projection derivative shapes")
    det = j[..., 0, 0] * j[..., 1, 1] - j[..., 0, 1] * j[..., 1, 0]
    if not np.isfinite(det).all() or (det.real == 0).any():
        raise ValueError("invalid or singular Jacobian")
    inv = j[..., ::-1, ::-1].swapaxes(-1, -2) * [[1., -1.], [-1., 1.]]
    inv /= det[..., None, None]
    half_lap = .5 * (hess[..., 0, 0] + hess[..., 1, 1])
    dlog = np.einsum("...ia,...aik->...k", inv, hess)
    return det, inv, half_lap, dlog


def predict(xy, c, q, sigma, project, *, area=1., ray=None, blur=0.,
            cutoff=np.inf, return_mask=False, match_blur=False):
    """返回各法的一点归一读数。xy[N,2]，c[N]，q[2]，area 为水平面积权。

    project(xy, jets=True) 返回 P[N,2], J[N,2,2], K[N,2,2,2]，
    project(xy, jets=False) 只返回 P，需支持 cub 的四点延拓。
    ray[2] 可选，为真实交点。blur 是各向同性像面标准差，cutoff 是核半径倍数。
    project、ray、area、c 可带复步扰动。返回的 mask 只表示基准点入选集。
    match_blur=True 且 blur>0 时附加两个像面高斯匹配对照，要求 blur/sigma 有界。
    """
    xy, c, q = np.asarray(xy), np.asarray(c), np.asarray(q)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy):
        raise ValueError("need an N by 2 ground grid")
    if c.shape != (len(xy),) or q.shape != (2,):
        raise ValueError("wrong material or query shape")
    area = np.broadcast_to(np.asarray(area), c.shape)
    if not ((area.real > 0).all() and np.isfinite(area).all()
            and np.isfinite(c).all() and np.isfinite(q).all()
            and np.isfinite(xy).all() and np.isfinite(sigma) and sigma > 0
            and np.isfinite(blur) and blur >= 0 and cutoff > 0):
        raise ValueError("invalid input or nonpositive ground weight")
    p, j, k = project(xy, jets=True)
    if p.shape != xy.shape or j.shape != (len(xy), 2, 2):
        raise ValueError("wrong projection shape")
    det, inv, lap, dlog = geometry(j, k)
    shift = sigma**2 * lap
    cub = sum(project(xy + step, jets=False) - p
              for step in np.vstack((np.eye(2), -np.eye(2))) * (np.sqrt(2.) * sigma)) / 4.
    shifts = {"peak": 0., "lap": shift, "tilt": shift + sigma**2 * product(j, dlog),
              "mass": shift, "cub": cub}
    if blur:
        # S = covariance / sigma**2. Scaling common to a query cancels.
        s = j @ j.swapaxes(-1, -2) + (blur / sigma)**2 * np.eye(2)
        ds = s[:, 0, 0] * s[:, 1, 1] - s[:, 0, 1]**2
        amplitude = 1. / np.sqrt(ds)
        if match_blur:
            shifts["tilt_psf"] = shifts["tilt"]
            shifts["mass_psf"] = shift - blur**2 * product(inv.swapaxes(-1, -2), dlog)
    else:
        amplitude = np.sign(det.real) / det
    values, masks = {}, {}

    def accumulate(name, r2, amp=1.):
        mask = r2.real <= cutoff**2
        if not np.isfinite(r2).all() or not mask.any():
            raise ValueError(f"{name}: nonfinite or empty kernel")
        # A real common factor cancels even for a complex directional derivative.
        w = (area * amp)[mask] * np.exp(-.5 * (r2[mask] - r2.real[mask].min()))
        values[name] = (w @ c[mask]) / w.sum()
        if return_mask:
            masks[name] = mask

    for name, b in shifts.items():
        v = (p - q + b) / sigma
        if blur:
            x, y = v.T
            r2 = (s[:, 1, 1] * x**2 - 2 * s[:, 0, 1] * x * y + s[:, 0, 0] * y**2) / ds
        else:
            z = product(inv, v)
            r2 = z[:, 0]**2 + z[:, 1]**2
        amp = amplitude if name in ("mass", "mass_psf") else 1.
        if name == "tilt_psf":
            amp = amplitude * np.sign(det.real) * det
        accumulate(name, r2, amp)
    if ray is not None:
        z = (xy - np.asarray(ray)) / sigma
        accumulate("ray", z[:, 0]**2 + z[:, 1]**2)
    return (values, masks) if return_mask else values
