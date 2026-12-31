"""R368 · 在双目等足迹族上更新真实相机系三维协方差。无训练器或图像依赖。"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

ARMS = ("trained", "flip", "thin", "ordered", "neutral")
S_MIN, S_MAX = (float(np.float32(np.exp(x))) for x in (-11., -1.5))
CLAMP = 1.3
TINY_INTERVAL = 1.e-10


def _box_interval(m0, gram, rate, bound, sign):
    """解 sign*(M(ρ)−bound² AAᵀ) ⪰ 0。以公共纵向为支点消元。"""
    h = sign*(m0-bound**2*gram)
    eps = 256*np.finfo(float).eps*np.abs(h).max(axis=(1, 2))
    z = h[:, 2, 2]
    vertical = h[:, :2, 2]
    # z 为零时，半正定要求纵向整行同时为零。
    allowed = (z > 0) | ((z >= -eps) & (abs(vertical).max(axis=1) <= eps))
    schur = h[:, :2, :2] - (vertical[:, :, None]*vertical[:, None, :]
                             / np.where(z > 0, z, np.inf)[:, None, None])
    x, y = schur[:, 0, 0], schur[:, 1, 1]
    allowed &= (x >= -eps) & (y >= -eps)
    center = -sign*schur[:, 0, 1]/rate
    radius = np.sqrt(np.maximum(x, 0)*np.maximum(y, 0))/rate
    return np.where(allowed, center-radius, np.inf), np.where(allowed, center+radius, -np.inf)


def design(xyz, camera):
    """按 (L,R,V) 排列的针孔雅可比。另标出视锥夹紧可能产生第三核线的行。"""
    fx, fy, base = [float(camera[k]) for k in ("fx", "fy", "base")]
    w, h = camera["width"], camera["height"]
    if min(fx, fy, base, w, h) <= 0 or not np.isfinite([fx, fy, base, w, h]).all():
        raise ValueError("camera")
    x, y, z = xyz.astype(float).T
    if not np.isfinite(xyz).all() or np.any(z <= 0):
        raise ValueError("centre")
    rays = np.column_stack((x/z, (x-base)/z, y/z))
    limits = CLAMP*np.array([w/fx, w/fx, h/fy])*.5
    packed = np.zeros((len(z), 3, 3))
    packed[:, :2, 0] = (fx/z)[:, None]
    packed[:, 2, 1] = fy/z
    packed[:, :, 2] = -rays*np.array([fx, fx, fy])/z[:, None]
    return packed, np.any(np.abs(rays) > limits, axis=1)


def marginal_family(A, left, right):
    """只用两个无模糊边际。返回物方协方差 S0+ρH，及含尺度边界的 ρ 闭包。"""
    if left.shape != right.shape or left.shape != (len(A), 2, 2):
        raise ValueError("two screen covariance arrays required")
    if not (np.isfinite(A).all() and np.isfinite(left).all() and np.isfinite(right).all()
            and np.allclose(left, left.transpose(0, 2, 1), atol=1e-12, rtol=1e-12)
            and np.allclose(right, right.transpose(0, 2, 1), atol=1e-12, rtol=1e-12)
            and np.allclose(left[:, 1, 1], right[:, 1, 1], atol=1e-12, rtol=1e-12)):
        raise ValueError("incompatible marginal geometry")
    vertical = left[:, 1, 1]
    if np.any(vertical <= 0):
        raise ValueError("singular row")
    p = left[:, 0, 1]/vertical
    q = right[:, 0, 1]/vertical
    a = left[:, 0, 0] - p*left[:, 0, 1]
    b = right[:, 0, 0] - q*right[:, 0, 1]
    if np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("singular residual")
    rate = np.sqrt(a*b)
    m0 = np.zeros_like(A, dtype=float)
    m0[:, 0, 0] = left[:, 0, 0]
    m0[:, 1, 1] = right[:, 0, 0]
    m0[:, 2, 2] = vertical
    m0[:, 0, 2] = m0[:, 2, 0] = left[:, 0, 1]
    m0[:, 1, 2] = m0[:, 2, 1] = right[:, 0, 1]
    m0[:, 0, 1] = m0[:, 1, 0] = p*q*vertical
    gram = A @ A.transpose(0, 2, 1)
    lb, ub = _box_interval(m0, gram, rate, S_MIN, 1)
    lc, uc = _box_interval(m0, gram, rate, S_MAX, -1)
    lo = np.maximum(-1., np.maximum(lb, lc))
    hi = np.minimum(1., np.minimum(ub, uc))
    inv = np.linalg.inv(A)
    base = inv @ m0 @ inv.transpose(0, 2, 1)
    term = inv[:, :, 0:1]*inv[:, None, :, 1]
    direction = rate[:, None, None]*(term+term.transpose(0, 2, 1))
    return dict(base=(base+base.transpose(0, 2, 1))*.5, direction=direction,
                lo=lo, hi=hi, a=a, b=b, p=p, q=q, mid=m0[:, 0, 1], rate=rate)


def family(state, camera):
    """解码当前场，训练相关仅用于已训练与变号代表。"""
    n = len(state["xyz"])
    for name, size in (("xyz", 3), ("scale", 3), ("quat", 4)):
        x = state[name]
        if not n or x.shape != (n, size) or x.dtype not in (np.float32, np.float64):
            raise ValueError("geometry requires float32/64 arrays of compatible shape")
    s = state["scale"].astype(float)
    q = state["quat"].astype(float)
    if (not np.isfinite(s).all() or (s < S_MIN).any() or (s > S_MAX).any() or
            not np.allclose(np.linalg.norm(q, axis=1), 1., rtol=0, atol=2e-6)):
        raise ValueError("source outside scale or quaternion limits")
    A, clipped = design(state["xyz"], camera)
    L = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()*s[:, None, :]
    projected = A @ L
    M = projected @ projected.transpose(0, 2, 1)
    left, right = M[:, ::2, ::2], M[:, 1:, 1:]
    model = marginal_family(A, left, right)
    rho = (M[:, 0, 1]-model["mid"])/model["rate"]
    if not np.isfinite(rho).all() or np.any(abs(rho) >= 1):
        raise ValueError("numerically singular source coupling")
    return dict(**model, rho=rho, clipped=clipped)


def target(model, arm):
    """不调用旧相关的三个代表仅依赖边际和尺度盒。不可实现的行在下游保留。"""
    lo, hi = model["lo"], model["hi"]
    if arm == "trained":
        return model["rho"].copy()
    if arm == "flip":
        return -model["rho"]
    if arm in ("ordered", "thin"):
        positive = np.maximum(0., lo)
        fract = .5 if arm == "ordered" else .999
        return np.where(hi-positive > TINY_INTERVAL, (1-fract)*positive+fract*hi, np.nan)
    if arm == "neutral":
        margin = 1e-6*(hi-lo)
        return np.where(lo > 0, lo+margin, np.where(hi < 0, hi-margin, 0.))
    raise ValueError("unknown orbit representative")


def _decompose(cov):
    """独立于原旋转的降序右手主轴。拒绝出界，不逐轴截断。"""
    val, mat = np.linalg.eigh(cov)
    scale = np.sqrt(np.maximum(val[:, ::-1], 0)).astype(np.float32)
    rot = mat[:, :, ::-1].copy()
    for k in (0, 1):
        v = rot[:, :, k]
        negative = v[np.arange(len(v)), abs(v).argmax(axis=1)] < 0
        v[negative] *= -1
    rot[:, :, 2] = np.cross(rot[:, :, 0], rot[:, :, 1])
    quat = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
    quat[quat[:, 0] < 0] *= -1
    ok = (val[:, 0] > 0) & (scale[:, 2] >= S_MIN) & (scale[:, 0] <= S_MAX)
    return scale, quat.astype(np.float32), ok


def update(state, camera, arm="ordered", *, requested=None):
    """生成新的可训练三轴场与逐核诊断，无输入改写。

    requested 可传逐核目标相关，长度 N，NaN 代表有意停步。任何不在
    合法区间内的请求均保留该核，调用方须查看 applied 和 reason。
    """
    m = family(state, camera)
    new = {k: np.array(v, copy=True) for k, v in state.items()}
    if requested is not None:
        want = np.asarray(requested, float).copy()
        if want.shape != m["rho"].shape:
            raise ValueError("one correlation per kernel required")
    else:
        want = target(m, arm)
    lo, hi = m["lo"], m["hi"]
    why = np.full(len(lo), "applied", dtype="U18")
    why[(want < lo) | (want > hi) | (abs(want) >= 1)] = "out_of_bounds"
    why[~np.isfinite(want)] = "no_target"
    why[(hi-lo) <= TINY_INTERVAL] = "empty_or_point"
    why[m["clipped"]] = "frustum"
    if arm == "trained" and requested is None:
        why[:] = "original"
    idx = np.flatnonzero(why == "applied")
    if idx.size:
        cov = m["base"][idx]+want[idx, None, None]*m["direction"][idx]
        scale, quat, ok = _decompose(cov)
        why[idx[~ok]] = "roundtrip_limit"
        new["scale"][idx[ok]] = scale[ok]
        new["quat"][idx[ok]] = quat[ok]
        # Binary32 轴分解后再验目标。写回完成与物方实际改变量分开计。
        actual = family(new, camera)["rho"]
        bad = abs(actual-want) > 1e-4
        if requested is None and arm in ("ordered", "thin"):
            bad |= actual <= 0
        if requested is None and arm == "flip":
            bad |= abs(actual**2-m["rho"]**2) > 2e-4
            bad |= (m["rho"] != 0) & (actual*m["rho"] >= 0)
        revert = bad & (why == "applied")
        why[revert] = "roundtrip_target"
        for key in ("scale", "quat"):
            new[key][revert] = state[key][revert]
    accepted = why == "applied"
    info = dict(source=m["rho"], requested=want, applied=accepted, reason=why,
                expected=np.where(accepted, want, m["rho"]), lo=lo, hi=hi,
                clipped=m["clipped"])
    return new, info


def fit_correspondences(state, camera, left, right, weights):
    """用同一核的若干像素对更新形状。只接受方向已定且共享中心的偏移。

    left: (N,K,2) 左像素相对本核左投影中心的 (du,dv)。
    right: (N,K) 对应右横坐标相对右投影中心的偏移。
    weights: (N,K) 非负，0 表示缺测。只更新使同一加权残差严格下降的核。
    这不是重新估计中心，也不把匹配当成监督真值。需要重建优化器状态。
    """
    m = family(state, camera)
    left, right, weights = [np.asarray(x, float) for x in (left, right, weights)]
    if (right.ndim != 2 or len(right) != len(m["rho"]) or
            left.shape != right.shape+(2,) or weights.shape != right.shape or
            not np.isfinite(weights).all() or np.any(weights < 0)):
        raise ValueError("invalid correspondence arrays")
    used = weights > 0
    if not (np.isfinite(left[used]).all() and np.isfinite(right[used]).all()):
        raise ValueError("invalid observed offset")
    u, v = np.moveaxis(np.where(used[:, :, None], left, 0.), 2, 0)
    a = (u-m["p"][:, None]*v)*np.sqrt(m["b"]/m["a"])[:, None]
    b = np.where(used, right, 0.)-m["q"][:, None]*v
    denom = (weights*a*a).sum(axis=1)
    legal = (denom > 1.e-10) & ~m["clipped"]
    lo, hi = np.maximum(0., m["lo"]), m["hi"]
    legal &= (hi-lo > TINY_INTERVAL)
    pad = (hi-lo)*1.e-6
    fit = (weights*a*b).sum(axis=1)/np.where(legal, denom, 1.)
    proposed = np.where(legal, np.clip(fit, lo+pad, hi-pad), np.nan)
    changed, info = update(state, camera, requested=proposed)
    rho = family(changed, camera)["rho"]

    def loss(r):
        return (weights*(a*r[:, None]-b)**2).sum(axis=1)

    current, revised = loss(m["rho"]), loss(rho)
    reject = info["applied"] & ((revised >= current) | (rho <= 0))
    for key in ("scale", "quat"):
        changed[key][reject] = state[key][reject]
    info["applied"][reject] = False
    info["reason"][reject] = "no_improvement"
    info["expected"][reject] = m["rho"][reject]
    info.update(loss_before=current, loss_after=np.where(reject, current, revised))
    return changed, info
