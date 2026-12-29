"""R320 单景独立复核。只接收内存中的预测、标定和参考，不导入生成器或估计器。"""
from math import fsum, isfinite

import numpy as np


_SIZE = (56, 104)
_CROP = np.s_[4:52, 18:86]
_MOVE = ("main", "point", "open", "texture", "median", "unit", "rival")
_ARMS = ("none", "box2", "gauss2", "witness", "panel", "unseen", "free",
         "seed", "reverse", *_MOVE, "pure")


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _real(arr, shape, name):
    a = np.asarray(arr)
    _need(a.shape == shape and a.dtype.kind in "iuf", name)
    _need(np.isfinite(a).all(), name)
    return a.astype(float, copy=False)


def _support(d):
    """裁区外保持供体。候选只由裁内十字给出，缺位置用域外哨兵填充。"""
    _need(np.array_equal(d["none"], d["seed"]), "none != seed")
    outside = np.ones(_SIZE, bool)
    outside[_CROP] = False
    for src, arms in (("witness", _MOVE), ("panel", ("pure",))):
        base = d[src]
        p = np.pad(base[_CROP], 1, constant_values=-1)
        labels = np.stack([p[1:-1, 1:-1], p[1:-1, :-2], p[1:-1, 2:],
                           p[:-2, 1:-1], p[2:, 1:-1]])
        for arm in arms:
            _need(np.array_equal(d[arm][outside], base[outside]), arm + " outside crop")
            _need((labels == d[arm][_CROP]).any(axis=0).all(), arm + " invalid donor")


def _geometry(pred, witness, f, b, cx, cy):
    eye = _real(pred["eye"], _SIZE, "eye")
    _need(np.isin(eye, (-1, 0, 1)).all(), "eye code")
    _need(np.array_equal(eye == 0, witness == pred["none"]), "eye support")
    _need(np.array_equal(witness, np.minimum(pred["none"], pred["free"])), "direction")
    xyz = _real(pred["xyz"], (*_SIZE, 1, 3), "xyz")
    x, y, z = xyz[:, :, 0].transpose(2, 0, 1)
    _need((z > 0).all(), "nonpositive depth")
    v, u = np.indices(_SIZE)
    for s in (-1, 0, 1):
        projected = cx + f * (x + s * b) / z
        _need(np.allclose(projected, u + s * witness, rtol=0, atol=1e-9), "u projection")
    _need(np.allclose(cy + f * y / z, v, rtol=0, atol=1e-9), "v projection")
    _need(np.allclose(f * b / z, witness, rtol=0, atol=1e-9), "metric scale")
    cov = _real(pred["cov"], (*_SIZE, 1, 3, 3), "cov")
    _need(np.allclose(cov, cov.swapaxes(-1, -2), rtol=1e-12, atol=1e-15), "cov symmetry")
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("cov positive definiteness") from exc


def _regions(ref):
    yield "all", np.ones(_SIZE, bool)[_CROP]
    if ref.get("visible") is not None:
        vis = np.asarray(ref["visible"])
        _need(vis.shape == (2, *_SIZE) and np.isin(vis, (0, 1)).all(), "visible")
        left, right = (side[_CROP].astype(bool) for side in vis)
        yield "one", left ^ right
        yield "both", left & right
        yield "neither", ~(left | right)
    if ref.get("edge") is not None:
        edge = np.asarray(ref["edge"])
        _need(edge.shape == _SIZE and np.isin(edge, (0, 1)).all(), "edge")
        yield "edge", edge[_CROP].astype(bool)


def _mean(a):
    return fsum(a) / a.size if a.size else None


def recount(pred, calibration, ref):
    """按输入分区复算逐臂读数。无标注的分区不返回，有标注的空分区均值为 None。"""
    f, b, cx, cy = (float(calibration[k]) for k in ("f", "b", "cx", "cy"))
    _need(all(map(isfinite, (f, b, cx, cy))) and f > 0 and b > 0, "calibration")
    d = {k: _real(pred[k], _SIZE, k) for k in _ARMS}
    for arm, a in d.items():
        _need(np.isin(a, np.arange(4, 29) / 2).all(), arm + " invalid disparity")
    _support(d)
    _geometry(pred, d["witness"], f, b, cx, cy)
    target = _real(ref["disparity"], _SIZE, "disparity")[_CROP]
    _need((target > 0).all(), "reference disparity")
    rows = []
    for area, mask in _regions(ref):
        truth = target[mask]
        # 分成 [0,.5]、(.5,1]、(1,+∞)，行是等权初值，列是候选结果。
        bounds = (0.5, 1.0)
        start = np.searchsorted(bounds, abs(d["seed"][_CROP][mask] - truth))
        for arm, a in d.items():
            value = a[_CROP][mask]
            err = abs(value - truth)
            end = np.searchsorted(bounds, err)
            matrix = np.bincount(3 * start + end, minlength=9).reshape(3, 3)
            axial = f * b * err / (value * truth)
            rows.append(dict(
                arm=arm, area=area, n=truth.size, bad=int(matrix[:, 2].sum()),
                fixed=int(matrix[2, :2].sum()), lost=int(matrix[:2, 2].sum()),
                fine_n=int(matrix[0].sum()), fine_lost=int(matrix[0, 1:].sum()),
                fine_bad=int(matrix[0, 2]), mae_px=_mean(err), mae_m=_mean(axial),
                fine_px=_mean(err[start == 0])))
    return rows
