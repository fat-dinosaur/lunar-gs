"""R401 共享的双目多峰提名和经典稠密对照。仅依赖输入数组。

内部分别在原生左右像素上使用 d = uL - uR。输入 old 和输出的视差
均为 D = d + offset，单位 px。只用左核的位置和形状限定输出范围。
front 为峰 0 的双向照片门，不是几何可见性的真值。任何标签越界都不
能充当观测。完成阶段允许弱证据位置外推，外推不增加照片质量。
"""

from time import perf_counter

import numpy as np
from scipy.ndimage import uniform_filter


_BAD = 4.0  # 最大合法代价 < 1，单条路径额外代价 <= .34。
_CHUNK = 4096
_DY, _DX = np.mgrid[-2:3, -2:3].reshape(2, -1)
_SPATIAL = np.exp(-(_DX**2 + _DY**2) / 8.0).astype(np.float32)


def _quarter(a, phase):
    """列中心是 phase+1.5+4i，行中心是 1.5+4j。舍弃不完整的块。"""
    h, w = a.shape
    n = (w - phase) // 4
    return a[:, phase:phase + 4*n].reshape(h // 4, 4, n, 4).mean(axis=(1, 3))


def _cost(a, b, start, stop, first, count, sign):
    """对参考眼的 [start, stop) 列建立代价，另一眼坐标为 i+sign*(first+k)。"""
    h, w = a.shape
    cost = np.full((h, stop - start, count), _BAD, np.float32)
    row = np.arange(h)
    rows = np.minimum(row + 3, h) - np.maximum(row - 2, 0)
    for k in range(count):
        shift = sign * (first + k)
        # 裁剪带以外仍取最多两个真邻居，不把裁剪边界当相机边界。
        l = max(0, start - 2, -shift)
        r = min(w, stop + 2, b.shape[1] - shift)
        il, ir = max(start, l), min(stop, r)
        if r - l < 2 or il >= ir:
            continue
        src = a[:, l:r]
        dst = b[:, l + shift:r + shift]
        col = np.arange(r - l)
        cols = np.minimum(col + 3, r - l) - np.maximum(col - 2, 0)
        n = rows[:, None] * cols
        norm = np.float32(25.0) / n.astype(np.float32)

        def box(x):
            return uniform_filter(x, 5, mode="constant") * norm

        ml, mr = box(src), box(dst)
        vl = np.maximum(box(src * src) - ml * ml, 0.0)
        vr = np.maximum(box(dst * dst) - mr * mr, 0.0)
        cov = box(src * dst) - ml * mr
        corr = np.clip(cov / np.sqrt((vl + 2.5e-5)*(vr + 2.5e-5)), -1., 1.)
        residual = src - dst
        grad = np.abs(np.gradient(residual, axis=1))
        err = np.abs(residual)
        c = .30*(1. - corr) + .20*err/(.06 + err) + .15*grad/(.035 + grad)
        c[n < 9] = _BAD
        cost[:, il - start:ir - start, k] = c[:, il - l:ir - l]
    return cost


def _paths(ref, cost):
    """四个轴各取正反向，递推仅访问存在的前驱。整行无标签时重启路径。"""
    out = np.zeros_like(cost)
    for along_x in (False, True):
        data = cost.swapaxes(0, 1) if along_x else cost
        dest = out.swapaxes(0, 1) if along_x else out
        image = ref.T if along_x else ref
        for step in (1, -1):
            c, s, a = data[::step], dest[::step], image[::step]
            for shift in ((0,) if along_x else (-1, 0, 1)):
                src = slice(max(0, -shift), c.shape[1] - max(shift, 0))
                tgt = slice(max(0, shift), c.shape[1] - max(-shift, 0))
                prev = c[0].copy()
                s[0] += prev
                for i in range(1, len(c)):
                    p = prev[src]
                    base = p.min(axis=1, keepdims=True)
                    p -= base
                    p[base[:, 0] >= 2.] = 0.
                    edge = np.abs(a[i, tgt] - a[i-1, src])
                    jump = np.minimum(p, (.08 + .26 / (1. + 18.*edge))[:, None])
                    np.minimum(jump[:, 1:], p[:, :-1] + .044, out=jump[:, 1:])
                    np.minimum(jump[:, :-1], p[:, 1:] + .044, out=jump[:, :-1])
                    prev = c[i].copy()
                    prev[tgt] += jump
                    s[i] += prev
    out *= .125
    return out


def _coarse(a, b, start, stop, first, count, lo, reverse):
    """反向只留最优和远峰差，正向保留三个分隔至少 12 原像素的局部极小。"""
    volume = _cost(a, b, start, stop, first, count, 1 if reverse else -1)
    score = _paths(a[:, start:stop], volume)
    del volume
    shape = score.shape[:2]
    tab = score.reshape(-1, count)
    row = np.arange(len(tab))
    best = tab.argmin(axis=1)
    best_c = tab[row, best]
    # 跨过局部盆地取最便宜的其它标签。即使没有另一处局部极小也能检出平坦谷。
    if reverse:
        cl = tab[row, np.maximum(0, best - 1)]
        cr = tab[row, np.minimum(count - 1, best + 1)]
        inner = (best > 0) & (best + 1 < count) & (cl < 2.) & (cr < 2.)
        delta = 2.*(cl - cr) / np.maximum(cl + cr - 2.*best_c, 1e-6)
        right = lo + 4*best + np.where(inner, np.clip(delta, -2., 2.), 0.)
        right[best_c >= 2.] = np.nan
    else:
        local = tab < 2.
        local[:, 1:] &= tab[:, 1:] < tab[:, :-1]
        local[:, :-1] &= tab[:, :-1] <= tab[:, 1:]
        labels = np.full((len(row), 3), -1, dtype=np.int64)
        costs = np.full((len(row), 3), np.inf, np.float32)

    def suppress(k):
        for delta in range(-2, 3):
            tab[row, np.clip(k + delta, 0, count - 1)] = _BAD

    suppress(best)
    alt = tab.min(axis=1)
    uniq = np.where((best_c < 2.) & (alt < 2.),
                    np.clip((alt - best_c) / .10, 0., 1.), 0.)
    if reverse:
        return right.reshape(shape), uniq.reshape(shape)
    tab[~local] = _BAD
    for j in range(3):
        k = best if j == 0 else tab.argmin(axis=1)
        value = best_c if j == 0 else tab[row, k]
        ok = value < 2.
        labels[ok, j] = k[ok]
        costs[ok, j] = value[ok]
        if j == 1:
            suppress(k)
    return labels.reshape(*shape, 3), costs.reshape(*shape, 3), uniq.reshape(shape)


def _native_cost(a, b, weight, aw, var):
    """5×5 支撑，截尾亮度误差和归一化相关由同一空间、左眼灰度权重计算。"""
    mb = (weight * b).sum(axis=1)
    vb = np.maximum((weight * b*b).sum(axis=1) - mb*mb, 0.)
    corr = (aw*b).sum(axis=1) / np.sqrt((var + 2.5e-5)*(vb + 2.5e-5))
    residual = b - a
    grad = .5 * np.abs(residual[:, 13] - residual[:, 11])
    err = (weight * np.minimum(np.abs(residual), .12)).sum(axis=1)
    return .34*(1. - np.clip(corr, -1., 1.)) + .20*err/.12 + .08*grad/(.04+grad)


def _cubic(right, index, x, d, width):
    """Catmull–Rom 行插值及横向导数。右端整数像素用左区间 t=1。"""
    jump = np.maximum(np.ceil(d).astype(np.intp), x - width + 5)
    q = index - jump[:, None]
    t = (jump - d).astype(np.float32)[:, None]
    a, b, c, e = right[q - 1], right[q], right[q + 1], right[q + 2]
    p1 = .5*(c - a)
    p2 = a - 2.5*b + 2.*c - .5*e
    p3 = .5*(e - a) + 1.5*(b - c)
    return b + t*(p1 + t*(p2 + t*p3)), p1 + t*(2.*p2 + t*3.*p3)


def _fine(left, right, width, x, y, nominal, low, high):
    """在整数谷上做抛物初始化，再联合求有收缩的亮度偏量和视差增量。"""
    index = (x + width*y)[:, None] + (_DX + width*_DY)
    a = left[index]
    weight = _SPATIAL / (1. + ((a - a[:, 12:13])/.20)**2)
    weight /= weight.sum(axis=1, keepdims=True)
    aw = weight * (a - (weight*a).sum(axis=1, keepdims=True))
    var = np.maximum((aw*a).sum(axis=1), 0.)
    scores = np.full((len(x), 9), np.inf, np.float32)
    for k in range(9):
        trial = nominal + k - 4
        ok = (trial >= low) & (trial <= high)
        if not ok.any():
            continue
        # 越界候选只用安全地址作向量计算，其代价保持无穷。
        b = right[index - np.clip(trial, low, high)[:, None]]
        scores[ok, k] = _native_cost(a, b, weight, aw, var)[ok]
    row = np.arange(len(x))
    k = scores.argmin(axis=1)
    center = nominal + k - 4
    d = center.astype(np.float64)
    cl, c, cr = (scores[row, np.clip(k + j, 0, 8)] for j in (-1, 0, 1))
    inside = (k > 0) & (k < 8) & np.isfinite(cl) & np.isfinite(cr)
    curvature = cl[inside] + cr[inside] - 2.*c[inside]
    delta = .5*(cl[inside] - cr[inside]) / np.maximum(curvature, 1e-6)
    d[inside] += np.clip(delta, -.5, .5)
    bias = np.zeros(len(x), np.float32)
    dmin, dmax = np.maximum(low, center - .85), np.minimum(high, center + .85)
    for scale in (.055, .032, .020):
        b, g = _cubic(right, index, x, d, width)
        err = b - a
        ww = weight / (1. + ((err - bias[:, None]) / scale)**2)
        mass = ww.sum(axis=1)
        wg = ww*g
        angle = wg.sum(axis=1)
        diag = (wg*g).sum(axis=1) + 2.5e-5*mass
        bias_diag = 1.20*mass
        be = (ww*err).sum(axis=1)
        # R(x-d-step) ≈ R(x-d)-g*step。消去偏量后解一维正规方程。
        step = ((wg*err).sum(axis=1) - angle*be/bias_diag) / np.maximum(
            diag - angle*angle/bias_diag, 1e-10)
        nxt = np.clip(d + np.clip(step, -.35, .35), dmin, dmax)
        bias = np.clip((be - angle*(nxt - d)) / bias_diag, -.08, .08).astype(np.float32)
        d = nxt
    b, g = _cubic(right, index, x, d, width)
    cost = _native_cost(a, b, weight, aw, var)
    rms = np.sqrt((weight*np.minimum((b-a-bias[:, None])**2, .12**2)).sum(axis=1))
    texture = np.sqrt((weight*g*g).sum(axis=1))
    fit = (texture/(texture+.012)) / (1. + (rms/.04)**2)
    return d, cost, fit


def _photos(left, right, x, y, lo, hi, low, high, stats):
    """纯照片路径。无 old 值、可用掩码、供者密度或后验评分输入。"""
    width = left.shape[1]
    phase = (-lo) % 4
    first = (lo + phase) // 4
    count = (hi - lo) // 4 + 1
    a, b = _quarter(left, 0), _quarter(right, phase)
    il, ir = int(x.min()//4), int(x.max()//4) + 1
    l, r = max(0, il - 8), min(a.shape[1], ir + 8)
    u, v = max(0, il - first - (count - 1) - 8), min(b.shape[1], ir - first + 8)
    cells = a.shape[0] * ((r - l) + max(0, v - u)) * count
    stats.update(quarter_labels=count, quarter_cells=cells, path_cells=8*cells,
                 quarter_left_cols=r-l, quarter_right_cols=max(0, v-u), phase=phase)
    tick = perf_counter()
    labels, values, gap = _coarse(a, b, l, r, first, count, lo, False)
    if u < v:
        rev, r_gap = _coarse(b, a, u, v, first, count, lo, True)
    else:
        rev = np.full((a.shape[0], 1), np.nan)
        r_gap = np.zeros_like(rev)
    stats["coarse_seconds"] = perf_counter() - tick
    tick = perf_counter()
    shape = x.shape
    x, y, low, high = (p.ravel() for p in (x, y, low, high))
    row, col = y // 4, x // 4 - l
    ul = gap[row, col]
    dims = (len(x), 3)
    peaks = np.full(dims, np.nan)
    ranking = np.full(dims, np.inf, np.float32)
    photo = np.full_like(ranking, np.inf)
    fit_lr = np.zeros_like(ranking)
    reverse_ok = np.zeros(dims, bool)
    f_left, f_right = left.ravel(), right.ravel()
    proposals = reverse_count = integer_count = 0
    for j in range(3):
        k = labels[row, col, j]
        d0 = lo + 4*k
        feasible = (k >= 0) & (low <= high) & (d0 + 4 >= low) & (d0 - 4 <= high)
        ids = np.flatnonzero(feasible)
        proposals += len(ids)
        for start in range(0, len(ids), _CHUNK):
            i = ids[start:start + _CHUNK]
            lower = np.maximum(low[i], d0[i] - 4)
            upper = np.minimum(high[i], d0[i] + 4)
            integer_count += int((upper - lower + 1).sum())
            d, c, fit = _fine(f_left, f_right, width, x[i], y[i], d0[i], low[i], high[i])
            # 与右四分之一分辨率像素中心 1.5+phase+4j 的距离最近者。
            q = np.floor((x[i] - d - phase + .5)/4.).astype(np.intp) - u
            good = (q >= 0) & (q < v - u)
            q = np.clip(q, 0, rev.shape[1] - 1)
            match = rev[row[i], q]
            good &= np.isfinite(match)
            e = np.where(good, np.abs(match - d), np.inf)
            ur = r_gap[row[i], q]
            lr = (.25 + .75*ur)/(1. + (e/2.)**2)
            reverse_count += int(good.sum())
            reverse_ok[i, j] = (e <= 2.) & (ur >= .20)
            dc = values[row[i], col[i], j] - values[row[i], col[i], 0]
            peaks[i, j] = d
            ranking[i, j] = c + .35*dc + .10*(1. - lr)
            photo[i, j] = c
            fit_lr[i, j] = fit*lr
    order = np.argsort(ranking, axis=1, kind="stable")
    peaks, ranking, photo, fit_lr, reverse_ok = (
        np.take_along_axis(p, order, axis=1)
        for p in (peaks, ranking, photo, fit_lr, reverse_ok))
    ok = np.isfinite(peaks)
    separation = np.zeros_like(ranking)
    for j in range(3):
        other = np.minimum(ranking[:, (j+1) % 3], ranking[:, (j+2) % 3])
        both = ok[:, j] & np.isfinite(other)
        single = ok[:, j] & ~both
        separation[both, j] = np.clip((other[both] - ranking[both, j])/.10, 0., 1.)
        separation[single, j] = ul[single]
    quality = fit_lr * (.25 + .75*separation)
    front = (ok[:, 0] & reverse_ok[:, 0] & (separation[:, 0] >= .20) &
             (photo[:, 0] <= .23) & (quality[:, 0] >= .16))
    stats.update(native_proposals=proposals, legal_integer_trials=integer_count,
                 native_irls_steps=3*proposals, reverse_checks_valid=reverse_count,
                 native_seconds=perf_counter()-tick, front=int(front.sum()))
    return (peaks.reshape(*shape, 3), ranking.reshape(*shape, 3),
            quality.reshape(*shape, 3), front.reshape(shape))


def _plane(value, weight, x, y, radius):
    """加权局部平面。用双精度中心二阶矩，缺支持处由调用方屏蔽。"""
    size = 2*radius + 1

    def total(z):
        return uniform_filter(z, size=size, mode="constant") * float(size*size)

    mass = np.maximum(total(weight), 0.)
    norm = np.maximum(mass, 1e-8)

    def mean(z):
        return total(weight*z) / norm

    mx, my, md = mean(x), mean(y), mean(value)
    xx = np.maximum(mean(x*x) - mx*mx, 0.) + .15
    yy = np.maximum(mean(y*y) - my*my, 0.) + .15
    xy = mean(x*y) - mx*my
    xd, yd = mean(x*value) - mx*md, mean(y*value) - my*md
    det = np.maximum(xx*yy - xy*xy, .0225)
    sx = np.clip((yy*xd - xy*yd)/det, -.45, .45)
    sy = np.clip((xx*yd - xy*xd)/det, -.45, .45)
    return md + np.clip(sx*(x - mx) + sy*(y - my), -3., 3.), mass


def _surface(d, support, x, y, low, high):
    """两次稳健降权。近窗有足够支持时优先近窗，跨层不平均窗预测。"""
    field = np.full(d.shape, np.nan)
    trust = np.zeros(d.shape)
    value = np.where(np.isfinite(d), d, 0.).astype(np.float64)
    base = np.where(np.isfinite(d), support, 0.).astype(np.float64)
    weight = base
    if not np.any(base > 0.):
        return field, trust, weight
    for _ in range(2):
        pred, _mass = _plane(value, weight, x, y, 5)
        weight = base*(.05 + .95/(1. + ((value - pred)/.90)**2))
    for radius, threshold, cap in ((31, 2., .40), (15, 1.5, .60),
                                   (7, .80, .85), (3, .50, 1.)):
        pred, mass = _plane(value, weight, x, y, radius)
        level = cap*np.clip(mass/5., .15, 1.)
        use = (mass >= threshold) & (level >= .4*trust) & (low <= pred) & (pred <= high)
        field[use] = pred[use]
        trust[use] = level[use]
    return field, trust, weight


def _complete(name, raw, q, old, old_weight, x, y, low, high, stats):
    """保留高质量原生照片解。缺少局部支持时先用照片峰，再用合法全域中位。"""
    # 统一两臂的计算精度。没有合法旧答时，不能因质量数组升格时机而分叉。
    q = np.asarray(q, dtype=np.float64)
    valid = np.isfinite(raw)
    measured = np.where(valid, raw, 0.)
    image_weight = np.clip((q - .035)/.25, 0., 1.)
    anchor = np.where(np.isfinite(old), old, 0.)
    debt = np.where(valid, q*((anchor - measured)/.75)**2, 0.)
    aw = .60 * old_weight / (1. + debt)
    weight = image_weight + aw
    seed = (image_weight*measured + aw*anchor)/np.maximum(weight, 1e-8)
    conflict = (np.abs(anchor - measured) > 1.5) & (aw > 0.) & (image_weight > 0.)
    seed[conflict] = np.where(aw[conflict] > image_weight[conflict],
                              anchor[conflict], measured[conflict])
    weight[conflict] = np.maximum(aw[conflict], image_weight[conflict])
    field, _trust, balanced = _surface(seed, weight, x, y, low, high)
    local = np.isfinite(field)
    reliable = balanced >= .10
    if reliable.any():
        fallback = float(np.median(seed[reliable]))
    elif valid.any():
        fallback = float(np.median(raw[valid]))
    elif np.any(aw > 0.):
        fallback = float(np.median(anchor[aw > 0.]))
    else:
        fallback = np.nan
    mix = np.clip((q - .035)/.16, 0., 1.)
    separate = valid & local & (np.abs(measured - field) > 1.5)
    mix[separate] = (q[separate] >= .10).astype(float)
    mix[~valid] = 0.
    out = raw.copy()
    replace = local & (mix == 0.)
    blend = local & (mix > 0.) & (mix < 1.)
    out[replace] = field[replace]
    out[blend] = field[blend] + mix[blend]*(measured[blend] - field[blend])
    broad = ~local & ~valid & (low <= fallback) & (fallback <= high)
    out[broad] = fallback
    direct = valid & ~(replace | blend)
    stats[name + "_photo"] = int(direct.sum())
    stats[name + "_photo_weak"] = int((direct & (q < .035)).sum())
    stats[name + "_plane"] = int(replace.sum())
    stats[name + "_blend"] = int(blend.sum())
    stats[name + "_median"] = int(broad.sum())
    stats[name + "_missing"] = int(np.isnan(out).sum())
    return out, np.select([direct & (q < .035), direct, replace, blend, broad],
                          [1, 2, 3, 4, 5], default=0).astype(np.uint8)


def estimate(left, right, old, x0, y0, offset, lo, hi):
    """左右整带灰度 [0,1]、左核原始修正视差 old、核左上角及原生 d 闭区间。

    classic 与 free 均未拼回 O。纯照片 peaks 按 peak_cost 升序，至多三项。
    peak_quality、quality、front 分别是逐峰质量、free 对应质量、峰 0 强门。
    anchor 是仅由合法 old 估计的局部平面。未答视差和峰代价为 NaN，
    未答质量为零。stats 的计数含全左核，含原答位置。
    """
    tick = perf_counter()
    left, right = (np.ascontiguousarray(a, dtype=np.float32) for a in (left, right))
    old = np.asarray(old, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 2 or old.ndim != 2:
        raise ValueError("左右灰度须为同形二维阵列，old 须为左核二维阵列")
    if not all(np.isfinite(v) and int(v) == v for v in (x0, y0, lo, hi)):
        raise ValueError("核左上角与原生搜索端点须为整数")
    x0, y0, lo, hi = map(int, (x0, y0, lo, hi))
    offset = float(offset)
    h, w = old.shape
    H, W = left.shape
    if min(H, W) < 8 or min(h, w) < 1 or H % 4 or W % 4:
        raise ValueError("整带行列须至少为 8 且均为 4 的倍数，左核须非空")
    if x0 < 0 or y0 < 0 or x0+w > W or y0+h > H:
        raise ValueError("左核越界")
    if lo > hi or not np.isfinite(offset) or lo + offset <= 0.:
        raise ValueError("须给出非空闭区间且整个区间的修正视差为正")
    for image in (left, right):
        if not np.isfinite(image).all() or image.min() < 0. or image.max() > 1.:
            raise ValueError("照片必须是 [0,1] 的有限灰度")
    y, x = np.indices((h, w), dtype=np.int64)
    x += x0
    y += y0
    # 右斑 5×5 加左右各一实像素供行插值。左斑沿用相同保守横边界。
    low = np.maximum(lo, x - (W-4))
    high = np.minimum(hi, x - 3)
    border = (x < 3) | (x > W-4) | (y < 2) | (y > H-3)
    high[border] = low[border] - 1
    stats = dict(core=h*w, geometry_rejected=int((low > high).sum()))
    peaks, cost, pquality, front = _photos(left, right, x, y, lo, hi, low, high, stats)
    smooth_start = perf_counter()
    xx, yy = (x - x0).astype(np.float64), (y - y0).astype(np.float64)
    vacant, zero = np.full((h, w), np.nan), np.zeros((h, w))
    raw, firstq = peaks[:, :, 0], pquality[:, :, 0]
    free, free_source = _complete("free", raw, firstq, vacant, zero, xx, yy, low, high, stats)
    quality = np.where(np.isfinite(raw) & np.isfinite(free),
                       firstq/(1. + ((free - raw)/.5)**2), 0.).astype(np.float32)

    # 至此未使用 old 的任何数值或缺失分布。经典臂取得相同峰、照片分与旧答。
    d_old = old - offset
    known = np.isfinite(d_old) & (d_old >= low) & (d_old <= high)
    stats["old_valid"] = int(known.sum())
    stats["old_discarded"] = int((~np.isnan(old) & ~known).sum())
    d_old = np.where(known, d_old, np.nan)
    prior, trust, anchor_w = _surface(d_old, known, xx, yy, low, high)
    supported = np.isfinite(prior)
    stats["anchor_supported"] = int(supported.sum())
    shift = np.where(supported[:, :, None], peaks - prior[:, :, None], 0.)
    penalty = .11*trust[:, :, None]*np.minimum((shift/.95)**2, 1.)
    adjusted = np.where(np.isfinite(peaks), cost + penalty, np.inf)
    choice = adjusted.argmin(axis=2)
    stats["anchor_switched"] = int((choice != 0).sum())
    chosen = np.take_along_axis(peaks, choice[:, :, None], axis=2)[:, :, 0]
    q = np.take_along_axis(pquality, choice[:, :, None], axis=2)[:, :, 0]
    agree = np.where(supported & np.isfinite(chosen),
                     trust/(1. + ((chosen - prior)/.8)**2), 0.)
    classic, classic_source = _complete("classic", chosen, np.maximum(q, .24*agree), d_old,
                        anchor_w, xx, yy, low, high, stats)
    stats.update(complete_seconds=perf_counter()-smooth_start, total_seconds=perf_counter()-tick)
    return dict(classic=classic + offset, free=free + offset, quality=quality,
                classic_source=classic_source, free_source=free_source,
                peaks=peaks + offset, peak_cost=np.where(np.isfinite(peaks), cost, np.nan),
                peak_quality=pquality, front=front, anchor=prior + offset, stats=stats)
