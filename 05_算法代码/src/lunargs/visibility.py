"""双目正交校正后的逐行折线可见性。只读预测格网，长度为 m，列号从零起。"""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Support:
    """四个 H×W 掩膜依次嵌套。visible 仅指未被已知曲面遮挡。"""
    target: np.ndarray
    sampleable: np.ndarray
    visible: np.ndarray
    supported: np.ndarray

    def counts(self) -> dict[str, int]:
        return {k: int(np.count_nonzero(getattr(self, k)))
                for k in ("target", "sampleable", "visible", "supported")}


@dataclass(frozen=True)
class StereoVisibility(Support):
    """视图轴按传入角度顺序排列。水平边 j 连接原格网的 j 和 j+1 列。"""
    angles_deg: tuple[float, float]
    gsd_m: float
    margin_px: int
    z_max_m: float | None
    context_margin_px: int
    invalid: np.ndarray        # H×W，目标内缺测
    u_px: np.ndarray           # 2×H×W，原宽度上的连续像面列
    out_of_frame: np.ndarray   # 目标有效，但落在可采样列区间外
    occluded: np.ndarray       # 只在该景可采样时判遮挡
    blocker_col: np.ndarray    # 最靠近相机的已知交点在地形上的连续列
    blocker_z_m: np.ndarray
    unknown_edge: np.ndarray   # 可能先穿过上下文边界
    unknown_gap: np.ndarray    # 可能经过曲面缺口，可与 unknown_edge 并存
    du_px: np.ndarray          # 2×H×(W−1)，无效边及目标外为 NaN
    reversed_edges: np.ndarray
    collapsed_edges: np.ndarray

    @property
    def folded_edges(self):
        """不再严格递增的边，含投影退化成点的边。"""
        return self.reversed_edges | self.collapsed_edges


def _front(u, z, finite, eps):
    """列号朝相机增大。把线段投影成离散射线编号区间，保留最前线段。

    同一射线上靠近相机等价于地面列更大。区间覆盖时只比较线段编号，
    每条射线仅对胜出线段求一次交点，不构造行×列×列的深度矩阵。
    """
    h, w = z.shape
    order = np.argsort(np.where(finite, u, np.inf), axis=1, kind="stable")
    sorted_u = np.take_along_axis(u, order, axis=1)
    start = np.take_along_axis(finite, order, axis=1)
    start[:, 1:] &= np.diff(sorted_u, axis=1) > eps
    # 跨行连续编号，但同一列坐标在不同行上绝不共用射线。
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, start.cumsum().reshape(h, w) - 1, axis=1)
    row, j = np.nonzero(finite[:, :-1] & finite[:, 1:])
    a, b = rank[row, j], rank[row, j + 1]
    lo = np.minimum(a, b)
    lengths = np.abs(b - a) + 1
    # 每个闭区间 [lo,hi] 展开为射线号。只展开真实覆盖的射线。
    first = lengths.cumsum() - lengths
    slots = np.repeat(lo - first, lengths) + np.arange(lengths.sum())
    winner = np.full((h*w,), -1, dtype=np.intp)
    np.maximum.at(winner, slots, np.repeat(j, lengths))
    near = winner[rank]
    i = np.arange(w)
    row = np.arange(h)[:, None]
    k = np.maximum(near, 0)
    left, right = u[row, k], u[row, k + 1]
    at_left = rank == rank[row, k]
    at_right = rank == rank[row, k + 1]
    # 共线段取靠近相机的端点。普通端点精确取 0 或 1，避免把自身误判成遮挡物。
    t = np.divide(u - left, right - left, out=at_right.astype(float),
                  where=~(at_left | at_right) & (near >= 0) & finite)
    x = k + t
    height = (1 - t)*z[row, k] + t*z[row, k + 1]
    blocked = finite & (near >= 0) & (x > i)
    return blocked, x, height


def _unknown(finite, reach, eps):
    """沿朝相机的方向，最早可能离开已知连续曲面的位置。"""
    w = finite.shape[1]
    col = np.arange(w)
    broken = ~(finite[:, :-1] & finite[:, 1:])
    gap = np.full(finite.shape, np.inf)
    gap[:, :-1] = np.where(broken, col[:-1], np.inf)
    next_gap = np.minimum.accumulate(gap[:, ::-1], axis=1)[:, ::-1]
    return reach > w - 1 - col + eps, reach > next_gap - col + eps


def _real(x):
    return isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x)


def stereo_visibility(z_m, angles_deg, gsd_m, *, margin_px=0, z_max_m=None,
                      context_margin_px=0) -> StereoVisibility:
    """预测曲面上双景可采样、模型可见、边界与缺口均有支撑的区域。

    u = c + (j-c) cos(a) - z sin(a)/gsd_m，v = 行号，c = (宽度-1)/2。
    正角相机在列递增侧。非有限值切断折线。评价边距和遮挡上下文边距
    按四边计像元。z_max_m 是事先固定的场内外上界，若未知，则每条未
    被挡的斜射线都可能被场外曲面挡住。只使用二维地形，不输入影像。
    """
    raw, angles = np.asarray(z_m), np.asarray(angles_deg)
    if (np.ma.isMaskedArray(z_m) or raw.ndim != 2 or raw.dtype.kind not in "fiu"
            or raw.shape[0] < 1 or raw.shape[1] < 2):
        raise ValueError("expected a real 2-D surface with at least two columns; use NaN for holes")
    if (np.ma.isMaskedArray(angles_deg) or angles.shape != (2,) or angles.dtype.kind not in "fiu"
            or not np.isfinite(angles).all() or np.any(np.abs(angles.astype(float)) >= 90)
            or angles[0] == angles[1]):
        raise ValueError("expected two distinct signed angles strictly between -90 and 90 degrees")
    if not _real(gsd_m) or gsd_m <= 0:
        raise ValueError("expected positive finite sampling distance in m")
    if (any(not isinstance(m, Integral) or isinstance(m, bool)
            for m in (margin_px, context_margin_px))
            or not 0 <= context_margin_px <= margin_px or 2*margin_px >= min(raw.shape)):
        raise ValueError("expected integer margins with context enclosing a nonempty target")
    h, w = raw.shape
    a, b = int(margin_px), int(context_margin_px)
    target = np.zeros((h, w), bool)
    target[a:h-a, a:w-a] = True
    finite = np.isfinite(raw)
    z = np.where(finite, raw, 0.).astype(float, copy=False)
    if z_max_m is not None:
        if not _real(z_max_m) or np.any(finite & (z > z_max_m)):
            raise ValueError("predeclared height ceiling must bound the predicted terrain")
        z_max_m = float(z_max_m)
    g = float(gsd_m)
    angles = tuple(map(float, angles))
    radians = np.deg2rad(angles)
    sin = np.sin(radians)[:, None, None]
    cos = np.cos(radians)[:, None, None]
    mid = (w-1)/2
    eps = 64*np.finfo(float).eps*w
    with np.errstate(over="ignore", invalid="ignore"):
        u = mid + (np.arange(w)-mid)*cos - z*sin/g
        du = cos - np.diff(z, axis=1)*sin/g
    if not np.isfinite(u).all() or not np.isfinite(du).all():
        raise ValueError("nonfinite projection of a finite surface")
    valid = target & finite
    du[:, ~(valid[:, :-1] & valid[:, 1:])] = np.nan
    outside = valid & ((u < -eps) | (u > w-1 + eps))
    can_sample = valid & ~outside
    hidden = np.zeros_like(outside)
    edge = np.zeros_like(outside)
    gap = np.zeros_like(outside)
    col = np.full_like(u, np.nan)
    height = np.full_like(u, np.nan)
    for view, angle in enumerate(radians):
        if angle == 0:  # 单值高度图的垂直射线没有前方邻居
            continue
        direction = 1 if angle > 0 else -1
        start = b if direction == 1 else w-1-b
        stop = w-b if direction == 1 else (b-1 if b else None)
        ix = (slice(a, h-a), slice(start, stop, direction))
        region = (view, *ix)
        zv, ok = z[ix], finite[ix]
        hit, x, depth = _front(u[region], zv, ok, eps)
        active = can_sample[region]
        blocked = active & hit
        hidden[region] = blocked
        col[region] = np.where(blocked, start + direction*x, np.nan)
        height[region] = np.where(blocked, depth, np.nan)
        # 按高度上界计算射线可能交地的最远水平距离（像元）。
        reach = np.inf if z_max_m is None else (z_max_m - zv)*abs(np.tan(angle))/g
        boundary, missing = _unknown(ok, reach, eps)
        edge[region] = active & ~hit & boundary
        gap[region] = active & ~hit & missing
    sampleable = can_sample.all(axis=0)
    visible = sampleable & ~hidden.any(axis=0)
    supported = visible & ~(edge | gap).any(axis=0)
    u[:, ~finite] = np.nan
    return StereoVisibility(
        target=target, sampleable=sampleable, visible=visible, supported=supported,
        angles_deg=angles, gsd_m=g, margin_px=a, z_max_m=z_max_m, context_margin_px=b,
        invalid=target & ~finite, u_px=u, out_of_frame=outside, occluded=hidden,
        blocker_col=col, blocker_z_m=height, unknown_edge=edge, unknown_gap=gap,
        du_px=du, reversed_edges=du < -eps, collapsed_edges=np.abs(du) <= eps)


def common_support(results: Iterable[StereoVisibility] | Mapping[str, StereoVisibility]) -> Support:
    """取各方法同一相机、边界及网格下的分层交集，保留固定目标。"""
    items = list(results.values() if isinstance(results, Mapping) else results)
    if not items or not all(isinstance(r, StereoVisibility) for r in items):
        raise ValueError("expected at least one stereo visibility result")
    configs = {(r.target.shape, r.angles_deg, r.gsd_m, r.margin_px, r.z_max_m, r.context_margin_px)
               for r in items}
    if len(configs) != 1:
        raise ValueError("incompatible cameras, grids or boundaries")
    return Support(items[0].target.copy(), *(np.logical_and.reduce([getattr(r, k) for r in items])
                                             for k in ("sampleable", "visible", "supported")))
