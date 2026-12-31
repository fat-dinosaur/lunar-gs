"""R398 的经典校正双目对手。输出左视差，单位 px。"""

import numpy as np
from scipy.ndimage import spline_filter1d, uniform_filter


_LABELS = np.arange(2.0, 18.01, 0.5)


def _local_plane(d, weight, x, y, radius):
    """以窗口中的加权均值为原点，解带斜率惩罚的正规方程。"""
    size = 2 * radius + 1

    def total(value):
        return uniform_filter(value, size=size, mode="constant") * (size * size)

    mass = total(weight)
    denom = np.maximum(mass, 1e-6)

    def average(value):
        return total(weight * value) / denom

    mx, my, md = average(x), average(y), average(d)
    xx = np.maximum(average(x * x) - mx * mx, 0.0) + 0.10
    yy = np.maximum(average(y * y) - my * my, 0.0) + 0.10
    xy = average(x * y) - mx * my
    xd = average(x * d) - mx * md
    yd = average(y * d) - my * md
    det = np.maximum(xx * yy - xy * xy, 0.01)
    sx = np.clip((yy * xd - xy * yd) / det, -0.4, 0.4)
    sy = np.clip((xx * yd - xy * xd) / det, -0.4, 0.4)
    correction = np.clip(sx * (x - mx) + sy * (y - my), -2.5, 2.5)
    return np.clip(md + correction, 2.0, 18.0), mass


def _prior(old, x, y):
    """仅用旧点。离群值可降低影响，最终是否保留旧点另行处理。"""
    known = np.isfinite(old)
    obs = np.where(known, old, 0.0)
    if not known.any():
        return np.full_like(old, 10.0), obs, obs
    base = known.astype(float)
    weight = base
    for _ in range(2):
        pred, _ = _local_plane(obs, weight, x, y, 5)
        weight = base / (1.0 + ((obs - pred) / 0.65) ** 2)
    pred, mass = _local_plane(obs, weight, x, y, 5)
    broad, broad_mass = _local_plane(obs, weight, x, y, 12)
    near = np.clip(mass / 5.0, 0.0, 1.0)
    far = np.clip(broad_mass / 8.0, 0.0, 1.0) * (1.0 - near)
    default = float(np.median(old[known]))
    field = near * pred + far * broad + (1.0 - near - far) * default
    return field, near + 0.5 * far, weight


def _coefficients(image):
    coeff = spline_filter1d(image, order=3, axis=1, mode="mirror")
    return np.pad(coeff, ((0, 0), (1, 2)), mode="reflect")


def _sample(coeff, row, col):
    """沿行求三次样条值和横向导数。有效性由调用方在截断坐标前判断。"""
    pos = np.clip(col, 0.0, coeff.shape[1] - 4)
    index = pos.astype(np.intp)
    t = pos - index
    a = coeff[row, index]
    b = coeff[row, index + 1]
    c = coeff[row, index + 2]
    d = coeff[row, index + 3]
    p1 = 0.5 * (c - a)
    p2 = 0.5 * (a - 2.0 * b + c)
    p3 = (d - a + 3.0 * (b - c)) / 6.0
    value = b + p2 / 3.0 + t * (p1 + t * (p2 + t * p3))
    gradient = p1 + t * (2.0 * p2 + 3.0 * t * p3)
    return value, gradient


def _cost(reference, other, prior=None):
    """5×5 相关只统计真正落在另眼的样本。越界标签留作带罚的空假设。"""
    h, w = reference.shape
    grid = np.arange(2 * w - 1) * 0.5
    table, _ = _sample(_coefficients(other), np.arange(h)[:, None], grid)
    coord = np.arange(w)[:, None] - _LABELS
    addr = np.maximum(0, (2.0 * coord).astype(np.intp))
    target = table[:, addr]
    src = reference[:, :, None]
    valid = np.broadcast_to(coord >= 0, target.shape).astype(float)

    def box(a):
        return uniform_filter(a, size=(5, 5, 1), mode="constant")

    support = box(valid)
    denom = np.maximum(support, 1e-8)

    def mean(a):
        return box(a * valid) / denom

    ml = mean(src)
    mr = mean(target)
    vl = np.maximum(0, mean(src * src) - ml * ml)
    vr = np.maximum(0, mean(target * target) - mr * mr)
    ncc = (mean(src * target) - ml * mr) / np.sqrt((vl + 2.5e-5) * (vr + 2.5e-5))
    ncc = np.clip(ncc, -1.0, 1.0)
    dl = np.gradient(reference, axis=1)[:, :, None]
    dr = 0.5 * (table[:, np.minimum(addr + 2, 2 * w - 2)]
                - table[:, np.maximum(addr - 2, 0)])
    gray = np.abs(src - target)
    gradient = np.abs(dl - dr)
    volume = (0.30 * (1.0 - ncc) + 0.24 * gray / (0.06 + gray)
              + 0.16 * gradient / (0.035 + gradient))
    volume[(valid == 0) | (support < 7.5 / 25.0)] = 0.47
    if prior is not None:
        pred, trust = prior
        offset = (_LABELS - pred[:, :, None]) / 0.85
        volume += 0.085 * trust[:, :, None] * np.minimum(offset * offset, 1.0)
    return np.ascontiguousarray(volume, dtype=np.float32)


def _accumulate(image, cost):
    """八个方向逐行递推。三列转移分别为不变、相邻半像素和任意跳跃。"""
    score = np.zeros_like(cost)
    for horizontal in (False, True):
        c = cost.swapaxes(0, 1) if horizontal else cost
        s = score.swapaxes(0, 1) if horizontal else score
        a = (image.T if horizontal else image).astype(np.float32)
        for direction in (1, -1):
            data, dest, ref = c[::direction], s[::direction], a[::direction]
            for shift in ((0,) if horizontal else (-1, 0, 1)):
                prev = data[0].copy()
                dest[0] += prev
                for i in range(1, len(data)):
                    old = ref[i - 1]
                    if shift:
                        prev = np.roll(prev, shift, axis=0)
                        old = np.roll(old, shift)
                    p2 = 0.08 + 0.26 / (1.0 + 18.0 * np.abs(ref[i] - old))
                    prev -= np.min(prev, axis=1, keepdims=True)
                    jump = np.minimum(prev, p2[:, None])
                    np.minimum(jump[:, 1:], prev[:, :-1] + 0.044, out=jump[:, 1:])
                    np.minimum(jump[:, :-1], prev[:, 1:] + 0.044, out=jump[:, :-1])
                    if shift:
                        # 斜线的起点处没有前驱，禁止环绕到图像另一侧。
                        jump[0 if shift > 0 else -1] = 0
                    prev = data[i] + jump
                    dest[i] += prev
    return score / 8.0


def _search(reference, other, prior=None):
    score = _accumulate(reference, _cost(reference, other, prior))
    k = score.argmin(axis=2)

    def read(index):
        return np.take_along_axis(score, index[:, :, None], axis=2)[:, :, 0]

    center = read(k)
    end = len(_LABELS) - 1
    l = read(np.maximum(k - 1, 0))
    r = read(np.minimum(k + 1, end))
    inside = (k > 0) & (k < end)
    shift = 0.25 * (l - r) / np.maximum(l + r - 2.0 * center, 1e-6)
    d = _LABELS[k] + np.where(inside, np.clip(shift, -0.25, 0.25), 0.0)
    other_basin = np.abs(_LABELS - _LABELS[k, None]) >= 1.5
    gap = np.where(other_basin, score, np.inf).min(axis=2) - center
    uniqueness = np.clip(gap / 0.11, 0.0, 1.0)
    return d, uniqueness


def _reverse(d, rev, uniq, x, y):
    """对连续右坐标做双向回查。近边界处不把复制值当观测。"""
    col = x - d
    lo = np.clip(np.floor(col).astype(np.intp), 0, d.shape[1] - 2)
    t = np.clip(col - lo, 0.0, 1.0)

    def read(a):
        return (1.0 - t) * a[y, lo] + t * a[y, lo + 1]

    error = np.abs(d - read(rev))
    visible = (col >= 1.0) & (col <= d.shape[1] - 2.0)
    score = visible * (0.25 + 0.75 * read(uniq)) / (1.0 + (error / 0.42) ** 2)
    return score, error


def _refine(left, right, coarse, quality, x, y):
    """稳健局部平面配准。每次解三个视差增量和一个收缩亮度偏量。"""
    h, w = left.shape
    dy, dx = np.mgrid[-2:3, -2:3].reshape(2, -1)
    ux = x.reshape(-1, 1) + dx
    vy = y.reshape(-1, 1) + dy
    valid = (ux >= 0) & (ux < w) & (vy >= 0) & (vy < h)
    ix = np.clip(ux, 0, w - 1)
    iy = np.clip(vy, 0, h - 1)
    reference = left[iy, ix]
    origin = coarse.reshape(-1, 1)
    delta = coarse[iy, ix] - origin
    spatial = np.exp(-(dx**2 + dy**2) / 5.0)
    affinity = 1.0 / (1.0 + ((reference - left.reshape(-1, 1)) / 0.22) ** 2)
    weight = (valid * spatial * (0.45 + 0.55 * affinity)
              * (0.25 + 0.75 * quality[iy, ix]) / (1.0 + (delta / 0.85) ** 2))

    # 初始坡度取自邻居。保持中心在已选代价谷内。
    basis = np.stack((np.ones_like(dx), dx, dy), axis=1).astype(float)
    normal = np.einsum("nk,ki,kj->nij", weight, basis, basis)
    normal += np.diag([0.1, 0.5, 0.5])
    rhs = np.einsum("nk,ki->ni", weight * delta, basis)
    start = np.linalg.solve(normal, rhs[:, :, None])[:, :, 0]
    plane = np.clip(start, -0.4, 0.4)
    plane[:, 0] = origin[:, 0]
    bias = np.zeros((h * w, 1))
    coeff = _coefficients(right)

    def evaluate():
        col = ux - (plane[:, :1] + plane[:, 1:2] * dx + plane[:, 2:3] * dy)
        value, grad = _sample(coeff, iy, col)
        return value - reference, grad, (col >= 0.0) & (col <= w - 1.0)

    for scale in (0.065, 0.045, 0.030, 0.022):
        residual, gradient, seen = evaluate()
        # R(x-d-δ) - L ≈ residual - R'(x-d) δ，故右端取正号。
        ww = weight * seen / (1.0 + ((residual - bias) / scale) ** 2)
        jac = np.empty((*residual.shape, 4), dtype=float)
        jac[:, :, :3] = gradient[:, :, None] * basis
        jac[:, :, 3] = 1.0
        wj = jac * ww[:, :, None]
        gram = np.einsum("nki,nkj->nij", wj, jac)
        force = np.einsum("nki,nk->ni", wj, residual)
        mass = ww.sum(axis=1) + 1e-5
        reg = np.array([2.5e-5, 1.6e-4, 1.6e-4, 0.3]) * mass[:, None]
        diagonal = np.arange(4)
        gram[:, diagonal, diagonal] += reg
        step = np.linalg.solve(gram, force[:, :, None])[:, :, 0]
        plane += np.clip(step[:, :3], [-0.35, -0.16, -0.16], [0.35, 0.16, 0.16])
        plane[:, :1] = np.clip(plane[:, :1], origin - 0.75, origin + 0.75)
        plane[:, 0] = np.clip(plane[:, 0], 2.0, 18.0)
        plane[:, 1:] = np.clip(plane[:, 1:], -0.5, 0.5)
        bias = np.clip(step[:, 3:4], -0.08, 0.08)
        del jac, wj

    residual, gradient, seen = evaluate()
    ww = weight * seen
    norm = ww.sum(axis=1) + 1e-6
    rms = np.sqrt((ww * np.minimum((residual - bias) ** 2, 0.12**2)).sum(axis=1) / norm)
    texture = np.sqrt((ww * gradient**2).sum(axis=1) / norm)
    fit = (texture / (0.012 + texture)) / (1.0 + (rms / 0.04) ** 2)
    return plane[:, 0].reshape(h, w), fit.reshape(h, w)


def _complete(d, quality, old, anchor_weight, x, y):
    """逐级取最小可用支持窗。外推与实测分离，弱支持不能覆盖可靠像素。"""
    observed = np.isfinite(old)
    anchor = np.where(observed, old, 0.0)
    image_w = np.clip((quality - 0.055) / 0.35, 0.0, 1.0)
    old_w = 0.55 * anchor_weight / (1.0 + quality * ((anchor - d) / 0.7) ** 2)
    w = old_w + image_w
    seed = (old_w * anchor + image_w * d) / np.maximum(w, 1e-8)
    supported = w > 0.1
    if supported.any():
        default = np.median(seed[supported])
    elif observed.any():
        default = np.median(old[observed])
    else:
        default = 10.0
    fill = np.full_like(d, default)
    for radius in (31, 15, 7, 3):
        surface, mass = _local_plane(seed, w, x, y, radius)
        mix = np.clip((mass - 1.0) / 3.0, 0.0, 1.0)
        fill += mix * (surface - fill)
    alpha = np.clip((quality - 0.03) / 0.16, 0.0, 1.0)
    return np.where(observed, old, np.clip(fill + alpha * (d - fill), 2.0, 18.0))


def estimate(left, right, old, f, B, cx, cy):
    """返回稠密左视差、附加接受掩码与越大越可信的分数。旧点原样保留。"""
    left, right, old = (np.asarray(a, dtype=float) for a in (left, right, old))
    if left.ndim != 2 or left.shape != right.shape or left.shape != old.shape:
        raise ValueError("左右图与旧视差必须同为 H×W")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("图像中存在非有限灰度")
    if np.any((old < 2.0) | (old > 18.0)):
        raise ValueError("旧点超出 [2,18] px")
    fb = float(f) * float(B)
    if not (np.isfinite(fb) and fb > 0):
        raise ValueError("需要正的有限 fB")
    # 同主点校正双目中 cx、cy 在视差和轴深换算中相消。
    y, x = np.indices(left.shape)
    field, support, anchor_weight = _prior(old, x, y)
    coarse, uniq = _search(left, right, (field, support))
    mirrored, mirror_uniq = _search(right[:, ::-1], left[:, ::-1])
    reverse = mirrored[:, ::-1]
    reverse_uniq = mirror_uniq[:, ::-1]
    closure, _ = _reverse(coarse, reverse, reverse_uniq, x, y)
    refined, fit = _refine(left, right, coarse, closure * uniq, x, y)
    closure, mismatch = _reverse(refined, reverse, reverse_uniq, x, y)
    quality = fit * uniq * closure
    dense = _complete(refined, quality, old, anchor_weight, x, y)
    change = np.abs(dense - refined)
    # 0.05 px 在本点对应的轴深误差以 10 mm 为尺度，作排序折减。
    depth_factor = 1.0 / (1.0 + (0.05 * fb / dense**2) / 0.010)
    measured = (x - dense >= 1.0) & (change <= 0.20) & (quality >= 0.08)
    confidence = measured * quality * depth_factor / (1.0 + (change / 0.10) ** 2)
    accept = np.isfinite(old) | (measured & (quality >= 0.16) & (mismatch <= 0.65))
    return dense, accept, confidence
