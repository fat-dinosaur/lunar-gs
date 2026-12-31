"""R386 人工场审计。只对追加核作一对一几何计分，距离单位均为像素。"""

from collections import deque
from collections.abc import Mapping
from math import fsum, hypot, isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment


_KEYS = {"xyz", "scale", "quat", "alpha", "gray", "id", "parent", "born"}


def _audit(before, after):
    """调用方应保存不与 after 共享可写存储的 before 快照。"""
    if set(before) != _KEYS or set(after) != _KEYS:
        raise ValueError("场必须恰有约定的八个字段")
    old = {k: np.asarray(before[k]) for k in _KEYS}
    new = {k: np.asarray(after[k]) for k in _KEYS}
    if old["xyz"].ndim != 2 or new["xyz"].ndim != 2:
        raise ValueError("xyz 必须是二维数组")
    n, m = len(old["xyz"]), len(new["xyz"])
    if m < n:
        raise ValueError("删除了旧核")
    widths = {"xyz": 3, "scale": 3, "quat": 4}
    for k in sorted(_KEYS):
        a, b = old[k], new[k]
        tail = [(widths[k],)] if k in widths else [(), (1,)]
        if (b.ndim == 0 or len(b) != m or b.shape[1:] not in tail
                or a.shape != (n,) + b.shape[1:]):
            raise ValueError(f"{k} 维度不符")
        kinds = "iu" if k in {"id", "parent", "born"} else "fiu"
        if a.dtype != b.dtype or b.dtype.kind not in kinds:
            raise ValueError(f"{k} 类型不符或发生变化")
        if a.tobytes(order="C") != b[:n].tobytes(order="C"):
            raise ValueError(f"{k} 旧核字节发生变化")
        if not np.isfinite(b).all():
            raise ValueError(f"{k} 含非有限值")

    ids = new["id"].reshape(-1)
    if np.unique(ids).size != m:
        raise ValueError("核标识重复")
    if m > n:
        if ((n and ids[n] <= ids[:n].max())
                or np.any(ids[n + 1:] <= ids[n:-1])):
            raise ValueError("新增标识未严格递增或未超过旧最大值")
        if np.any(new["parent"][n:] != -1):
            raise ValueError("新增核必须无父核")
        if n and new["born"][n:].min() <= new["born"][:n].max():
            raise ValueError("新增核出生标记必须晚于全部旧核")

    # 非零四元数按单位化解释，其旋转为正交变换。直接验主轴方差，
    # 避免旋转后再求特征值的舍入误差，也不依赖四元数分量的排列。
    if np.any(~np.any(new["quat"] != 0, axis=1)):
        raise ValueError("零四元数不定义旋转")
    scale = new["scale"].astype(np.float64)
    with np.errstate(over="ignore", under="ignore"):
        variance = scale * scale
    if (np.any(scale <= 0) or np.any(variance <= 0)
            or not np.isfinite(variance).all()):
        raise ValueError("半轴或双精度主轴方差不为有限正数")
    return new["xyz"][n:].astype(np.float64)


def _inputs(cam, before, after, targets):
    xyz = _audit(before, after)
    t = np.asarray(targets, dtype=np.float64)
    if t.shape == (0,):
        t = t.reshape(0, 3)
    if t.ndim != 2 or t.shape[1] != 3 or not np.isfinite(t).all():
        raise ValueError("真值应为有限的 N×3 数组")
    fx, fy, cx, cy, base = (
        float(cam[k] if isinstance(cam, Mapping) else getattr(cam, k))
        for k in ("fx", "fy", "cx", "cy", "base")
    )
    if not all(map(isfinite, (fx, fy, cx, cy, base))) or min(fx, fy, base) <= 0:
        raise ValueError("相机参数无效")
    x, y, z = xyz.T
    if np.any(z <= 0):
        raise ValueError("新增核必须在左相机前方")
    p = np.column_stack((cx + fx * x / z, cy + fy * y / z, fx * base / z))
    if not np.isfinite(p).all():
        raise ValueError("新增核投影非有限")
    return p.tolist(), t.tolist()


def evaluate(cam, before, after, targets):
    """左相机坐标系，右、下、前为正，正基线。pairs 的两序号均从零起。"""
    pred, truth = _inputs(cam, before, after, targets)
    n, m = len(pred), len(truth)
    pairs = []
    if n and m:
        # 较小一侧每行设一条独立弃配边。任一真匹配总误差至多 k，
        # 故一次弃配的代价 k+1 令基数优先，同基数再取误差和最小。
        swap = n > m
        rows, cols = (truth, pred) if swap else (pred, truth)
        k, l = len(rows), len(cols)
        cost = np.full((k, l + k), np.inf)
        for i, (u, v, d) in enumerate(rows):
            cost[i, l + i] = k + 1
            for j, (x, y, s) in enumerate(cols):
                error = max(hypot(u - x, v - y), abs(d - s))
                if error <= 1.0:
                    cost[i, j] = error
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii.tolist(), jj.tolist()):
            if j < l:
                a, b = (j, i) if swap else (i, j)
                pairs.append((a, b, float(cost[i, j])))
        pairs.sort()
    tp = len(pairs)
    return dict(nt=m, added=n, tp=tp, fp=n - tp, fn=m - tp,
                dist_sum=fsum(e for _, _, e in pairs), pairs=pairs)


def flow(cam, before, after, targets):
    """独立重建二分图，逐个左顶点用交替增广路核对最大基数。"""
    pred, truth = _inputs(cam, before, after, targets)
    edges = [[j for j, (a, b, c) in enumerate(truth)
              if abs(c - d) <= 1.0 and hypot(a - u, b - v) <= 1.0]
             for u, v, d in pred]
    left = {}
    right = {}
    for root in range(len(pred)):
        queue = deque([root])
        prev = {}
        while queue:
            i = queue.popleft()
            for j in edges[i]:
                if j in prev:
                    continue
                prev[j] = i
                if j in right:
                    queue.append(right[j])
                    continue
                # 找到未占用的真值。沿交替路回溯，直到未占用的根。
                while j is not None:
                    i = prev[j]
                    old = left.get(i)
                    left[i] = j
                    right[j] = i
                    j = old
                queue.clear()
                break
    return len(right)
