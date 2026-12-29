"""R288 双灯双目非高斯对照。只接收内存数组，直接执行仅跑合成自检。"""

from contextlib import contextmanager

import cv2 as cv
import numpy as np

D0, ND = 64, 304
D1 = D0 + ND
CAP = 31


@contextmanager
def cpu_only():
    """限制当前进程并在退出时恢复。请在独占的串行进程调用。"""
    threads, use_cl = cv.getNumThreads(), cv.ocl.useOpenCL()
    try:
        cv.setNumThreads(1)
        cv.ocl.setUseOpenCL(False)
        yield
    finally:
        cv.setNumThreads(threads)
        cv.ocl.setUseOpenCL(use_cl)


def _check(left, right, vl, vr):
    if left.ndim != 3 or left.shape[0] != 2 or left.shape != right.shape:
        raise ValueError("两眼均须按相同灯序给出 (2,H,W)")
    if min(left.shape[1:]) < 9 or left.shape[2] < D1 + 32:
        raise ValueError("输入宽度应容纳完整视差搜索和边界")
    for image in (left, right):
        if image.dtype != np.uint16 or image.max() > 4095:
            raise ValueError("只接受 uint16 容器中的 12 bit DN")
    for mask in (vl, vr):
        if mask.dtype != np.bool_ or mask.shape != left.shape:
            raise ValueError("每一灯和每一眼均须提供同形布尔几何掩膜")
        if not np.array_equal(mask[0], mask[1]):
            raise ValueError("两灯校正支撑不同，请先核对是否同站同格")
    return vl[0], vr[0]


def _g(x):
    return np.rint(255 * np.sqrt(x.astype(np.float32) / 4095)).astype(np.uint8)


def _pack(gray):
    return np.stack((gray[0], gray[1], np.full_like(gray[0], CAP)), axis=-1)


def _angle(dn, valid):
    a = np.arctan2(dn[1].astype(np.float32), dn[0].astype(np.float32))
    ok = valid & (dn.max(axis=0) > 0) & (dn.max(axis=0) < 4094)
    return np.where(ok, np.rint(a * (510 / np.pi)), 0).astype(np.uint8), ok


def _sgm(x, y, ml, mr, lights):
    alg = cv.StereoSGBM_create(
        minDisparity=D0, numDisparities=ND, blockSize=5,
        P1=200 * lights, P2=800 * lights, preFilterCap=CAP,
        disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
        speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM,
    )
    d = alg.compute(x, y).astype(np.float32) / 16
    # 最近整数右落点。几何掩膜仅用于输出，不能阻断路径上的信息传递。
    xr = np.arange(d.shape[1]) - np.rint(d).astype(np.int32)
    ok = ml & (d >= D0) & (d < D1) & (xr >= 0) & (xr < d.shape[1])
    ok &= np.take_along_axis(mr, np.clip(xr, 0, d.shape[1] - 1), axis=1)
    d[~ok] = np.nan
    return d


def _support(mask, k):
    return cv.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8),
                    borderType=cv.BORDER_CONSTANT, borderValue=0).astype(bool)


def _wta(a, b, ml, mr):
    """角图 9×9 SAD，逐标签流式遍历，全窗有效。并列最优保留小视差。"""
    vl, vr = _support(ml, 9), _support(mr, 9)
    best = np.full(a.shape, 32767, np.int16)
    out = np.full(a.shape, np.nan, np.float32)
    for k in range(D0, D1):
        residual = cv.absdiff(a[:, k:], b[:, :-k])
        c = cv.boxFilter(residual, cv.CV_16S, (9, 9), normalize=False,
                         borderType=cv.BORDER_CONSTANT)
        improve = vl[:, k:] & vr[:, :-k] & (c < best[:, k:])
        np.copyto(best[:, k:], c, where=improve)
        np.copyto(out[:, k:], np.float32(k), where=improve)
    return out


def _texture_pick(x, ml, d0, d1):
    """单灯视差封存后，按左窗 5×5 灰度方差投票。并列时保留小视差。"""
    def energy(g):
        a = g.astype(np.float64)
        total = cv.boxFilter(a, -1, (5, 5), normalize=False)
        sq = cv.boxFilter(a*a, -1, (5, 5), normalize=False)
        return 25*sq - total*total

    e0, e1 = energy(x[0]), energy(x[1])
    e0[~np.isfinite(d0)] = -1
    e1[~np.isfinite(d1)] = -1
    out = np.where(e0 > e1, d0, np.where(e1 > e0, d1, np.fmin(d0, d1)))
    out[~_support(ml, 5)] = np.nan
    return out


def _score(x, y, ml, mr, d):
    """中心的同一候选平移整个 5×5 窗。两灯共同评分，分行控制内存。"""
    h, w = d.shape
    cost = np.full(d.shape, np.inf, np.float32)
    sl, sr = _support(ml, 5), _support(mr, 5)
    for start in range(0, h, 24):
        band = d[start:start+24]
        rows, cols = np.nonzero(np.isfinite(band) & (band >= D0) & (band < D1))
        rows += start
        loc = cols - d[rows, cols].astype(np.float64)
        lo, hi = np.floor(loc).astype(int), np.ceil(loc).astype(int)
        pos = (lo >= 0) & (hi < w) & sl[rows, cols]
        pos &= sr[rows, np.clip(lo, 0, w-1)] & sr[rows, np.clip(hi, 0, w-1)]
        if not pos.any():
            continue
        rows, cols = rows[pos], cols[pos]
        t = (loc[pos] - lo[pos]).astype(np.float32)
        lo, hi = lo[pos], hi[pos]
        s = np.zeros((2, t.size), np.float32)
        for v in range(-2, 3):
            for u in range(-2, 3):
                right = (1-t)*y[:, rows+v, lo+u] + t*y[:, rows+v, hi+u]
                s += np.minimum(np.abs(x[:, rows+v, cols+u]-right), CAP)
        cost[rows, cols] = s.sum(axis=0) / 50
    return cost


def _select(x, y, ml, mr, d0, d1):
    if d0.shape != ml.shape or d1.shape != ml.shape:
        raise ValueError("单灯候选须为两幅同格视差图，像素单位，缺失用 NaN")
    c0, c1 = (_score(x, y, ml, mr, d) for d in (d0, d1))
    out = np.where(c0 < c1, d0, np.where(c1 < c0, d1, np.fmin(d0, d1)))
    out[~np.isfinite(np.minimum(c0, c1))] = np.nan
    return out.astype(np.float32)


def postselect(left, right, valid_left, valid_right, d0, d1):
    """供两份外部单灯强候选使用。d0、d1 均为二维左格视差，不接收参考深度。"""
    with cpu_only():
        ml, mr = _check(left, right, valid_left, valid_right)
        return _select(_g(left), _g(right), ml, mr, d0, d1)


def late_fuse(d0, d1, selected):
    """同一左格的保守后融合对照。仅在近一致处平均，两条缺失时不补空间洞。"""
    if not (d0.shape == d1.shape == selected.shape):
        raise ValueError("候选与后选必须同格")
    ok0 = np.isfinite(d0) & (d0 >= D0) & (d0 < D1)
    ok1 = np.isfinite(d1) & (d1 >= D0) & (d1 < D1)
    both = ok0 & ok1
    out = np.full(d0.shape, np.nan, np.float32)
    out[ok0 & ~ok1] = d0[ok0 & ~ok1]
    out[ok1 & ~ok0] = d1[ok1 & ~ok0]
    agree = np.zeros_like(both)
    agree[both] = np.abs(d0[both]-d1[both]) <= 1
    out[agree] = (d0[agree]+d1[agree]) / 2
    conflict = both & ~agree
    out[conflict] = selected[conflict]
    return out


def compare(left, right, valid_left, valid_right, *, include_wta=True):
    """同站同格 (2,H,W)。返回各臂的 float32 视差全图，不做评价域选择。"""
    with cpu_only():
        ml, mr = _check(left, right, valid_left, valid_right)
        x, y = _g(left), _g(right)
        ans = {f"single{k}": _sgm(x[k], y[k], ml, mr, 1) for k in (0, 1)}
        ans["max"] = _sgm(x.max(0), y.max(0), ml, mr, 1)
        ans["mean"] = _sgm(_g(left.mean(0, dtype=np.float32)),
                           _g(right.mean(0, dtype=np.float32)), ml, mr, 1)
        ans["joint"] = _sgm(_pack(x), _pack(y), ml, mr, 2)
        ans["texture"] = _texture_pick(x, ml, ans["single0"], ans["single1"])
        ans["post"] = _select(x, y, ml, mr, ans["single0"], ans["single1"])
        ans["late"] = late_fuse(ans["single0"], ans["single1"], ans["post"])
        a, vl = _angle(left, ml)
        b, vr = _angle(right, mr)
        ans["angle"] = _sgm(a, b, vl, vr, 1)
        if include_wta:
            ans["angle_wta"] = _wta(a, b, vl, vr)
        return ans


def compare_labels(left, right, valid_left, valid_right):
    """固定同一代价、有效域、平局规则，隔离整数标签在取最小值之前或之后合并。"""
    with cpu_only():
        ml, mr = _check(left, right, valid_left, valid_right)
        x, y = _g(left), _g(right)
        sl, sr = _support(ml, 5), _support(mr, 5)
        # 两灯代价之和最多 2*25*31。逐视差取最小，禁止循环边界。
        best = np.full((3,) + ml.shape, 32767, np.int16)
        labels = np.full((3,) + ml.shape, np.nan, np.float32)
        for k in range(D0, D1):
            ok = sl[:, k:] & sr[:, :-k]
            costs = []
            for light in (0, 1):
                a = cv.absdiff(x[light, :, k:], y[light, :, :-k])
                np.minimum(a, CAP, out=a)
                costs.append(cv.boxFilter(a, cv.CV_16S, (5, 5), normalize=False,
                                          borderType=cv.BORDER_CONSTANT))
            costs.append(costs[0] + costs[1])
            for j, cost in enumerate(costs):
                win = ok & (cost < best[j, :, k:])
                np.copyto(best[j, :, k:], cost, where=win)
                np.copyto(labels[j, :, k:], np.float32(k), where=win)
        d0, d1, together = labels
        picked = _select(x, y, ml, mr, d0, d1)
        if not np.array_equal(np.isfinite(picked), np.isfinite(together)):
            raise ArithmeticError("同一离散标签域的后选与合选支撑不一致")
        return dict(light0=d0, light1=d1, pick=picked, together=together)


def selfcheck():
    """小型确定性算例。无文件输入输出，不使用随机种子。"""
    rows, cols = np.indices((48, 608))
    u = 1 + (cols*173 + rows*139 + cols*rows*31 + cols**2*19) % 3871
    v = 1 + (cols*277 + rows*71 + cols*rows*97 + rows**2*23) % 3899
    left = np.stack((u, v)).astype(np.uint16)
    right = np.zeros_like(left)
    truth = 96
    right[:, :, :-truth] = left[:, :, truth:]
    vl = np.ones_like(left, bool)
    vr = vl.copy()
    vr[:, :, -truth:] = False
    roi = np.s_[8:40, 400:568]
    ans = compare(left, right, vl, vr)
    swap = compare(left[::-1], right[::-1], vl, vr, include_wta=False)
    for k, d in ans.items():
        a = d[roi]
        usable = np.isfinite(a)
        assert np.count_nonzero(usable) >= a.size * 0.95, k
        assert np.max(np.abs(a[usable]-truth)) <= 0.25, k
        print(k, int(usable.sum()), float(np.max(np.abs(a[usable]-truth))))
        if k in ("max", "mean", "joint", "post", "texture", "late"):
            np.testing.assert_array_equal(d, swap[k])
    for k in ("post", "texture"):
        keep = np.isfinite(ans[k])
        assert np.all(((ans[k] == ans["single0"]) | (ans[k] == ans["single1"]))[keep])
    with cpu_only():
        x, y = _g(left), _g(right)
        blank = np.full_like(x[0], CAP)
        padded = _sgm(_pack((x[0], blank)), _pack((y[0], blank)), vl[0], vr[0], 1)
        np.testing.assert_array_equal(padded, ans["single0"])
        # 角度的双零、饱和、单零三个分支。
        dn = np.array([[[0, 4094, 0]], [[0, 10, 12]]], np.uint16)
        a, ok = _angle(dn, np.ones((1, 3), bool))
        assert ok.tolist() == [[False, False, True]] and a[0, 2] == 255
        # 同一真实平移，两灯各自只能在半幅见光。合并输入仍有全幅对应。
        piece = left.copy()
        piece[0, :, 476:] = 0
        piece[1, :, :476] = 0
        pair = np.zeros_like(piece)
        pair[:, :, :-truth] = piece[:, :, truth:]
        joint = _sgm(_pack(_g(piece)), _pack(_g(pair)), vl[0], vr[0], 2)
        assert np.all(np.abs(joint[roi]-truth) <= 0.25)
    real = np.full(u.shape, truth, np.float32)
    other = real + 17.5
    selected = postselect(left, right, vl, vr, other, real)
    assert np.all(selected[roi] == truth)
    assert np.isnan(selected[:, :truth+2]).all()
    blocked = vr.copy()
    blocked[:, 18, 340] = False
    sel = postselect(left, right, vl, blocked, real, np.full_like(real, np.nan))
    assert np.isnan(sel[18, 340+truth]) and np.isnan(sel[18, 340+truth+2])
    assert sel[18, 340+truth+3] == truth
    try:
        broken = vl.copy()
        broken[0, 7, 407] = False
        _check(left, right, broken, vr)
    except ValueError:
        pass
    else:
        raise AssertionError("两灯校正支撑不一致时未拒绝")
    da = np.array([[96, 96, np.nan, 89, np.nan, 112]], np.float32)
    db = np.array([[97, 99, 81, np.nan, np.nan, 100]], np.float32)
    chosen = np.array([[96, 99, np.nan, np.nan, np.nan, np.nan]], np.float32)
    np.testing.assert_array_equal(late_fuse(da, db, chosen),
                                  [[96.5, 99, 81, 89, np.nan, np.nan]])
    # 窗聚合和候选筛选不交换。
    angles = np.array([[0, 1.0], [0.6, 0.6]])
    assert angles.sum(1).argmin() != (1-np.cos(angles)).sum(1).argmin()
    rows_cost = np.array([[0, 4, 10], [10, 4, 0]])
    assert rows_cost.sum(0).argmin() not in rows_cost.argmin(1)
    # 把上面的三标签反例落实为两眼 12 位 DN 数组。G(258,291,345) 分别为 64,68,74。
    flat = np.full((2, 9, 424), 258, np.uint16)
    code = np.full_like(flat, 1032)
    for d, pair in ((96, (258, 345)), (132, (291, 291)), (180, (345, 258))):
        code[:, :, 416-d-2:416-d+3] = np.array(pair, np.uint16)[:, None, None]
    valid = np.ones_like(flat, bool)
    result = compare_labels(flat, code, valid, valid)
    expected = dict(light0=96, light1=180, pick=96, together=132)
    assert {k: v[4, 416] for k, v in result.items()} == expected
    assert np.isnan(result["together"][:, :D0+2]).all()
    assert np.isnan(result["together"][:2]).all()
    # 标签域相同，联合整数最小值处的代价绝不高于后选。
    with cpu_only():
        xx, yy = _g(flat), _g(code)
        joint_cost = _score(xx, yy, valid[0], valid[0], result["together"])
        pick_cost = _score(xx, yy, valid[0], valid[0], result["pick"])
    assert np.all(joint_cost <= pick_cost)
    assert joint_cost[4, 416] == 4 and pick_cost[4, 416] == 5
    print("labels", expected, "cost", float(pick_cost[4, 416]), float(joint_cost[4, 416]))
    print("OK", "OpenCV", cv.__version__, "NumPy", np.__version__)


if __name__ == "__main__":
    selfcheck()
