"""固定高斯场上的一维区间运算。长度 m，像面 px。无训练、无真值参数。"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    lo: float = -8.0
    hi: float = 8.0
    opacity_min: float = 0.2
    radius: float = 0.32
    mass: float = 0.16
    shift: float = 0.05
    variation: float = 0.045
    epsilon: float = 0.22
    budget: float = 0.50
    bad: int = 1


C = Config()
TOL = 1e-12


def lift(p, B, c, b):
    """p = B @ xy + c*z + b。返回 xy = a + t*z 的两项。"""
    return np.linalg.solve(B, p - b), -np.linalg.solve(B, c)


def compose(z, alpha):
    """自上向下，给定等高层输入顺序。返回高度、未归一化权重。"""
    z, alpha = np.asarray(z, float), np.asarray(alpha, float)
    if (z.ndim != 1 or z.shape != alpha.shape or not np.isfinite(z).all()
            or not np.all((alpha >= 0) & (alpha <= 1))):
        raise ValueError("invalid ray")
    order = np.argsort(-z, kind="stable")
    a = alpha[order]
    return z[order], a * np.cumprod(np.r_[1.0, 1 - a])[:-1]


def union(intervals):
    """合并相交或接触的闭区间，保留孤立点。"""
    result = []
    for a, b in sorted(intervals):
        if a > b:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def level_set(rows, threshold):
    """加权闭区间的覆盖量 >= threshold。相同端点先加后减。"""
    events = []
    for a, b, w in rows:
        if a <= b and w > 0:
            events.extend([(a, 0, w), (b, 1, -w)])
    out, total = [], 0.0
    for x, _, change in sorted(events):
        before = total >= threshold - TOL
        total += change
        after = total >= threshold - TOL
        if not before and after:
            start = x
        elif before and not after:
            out.append((start, x))
    return union(out)


def intersect(left, right):
    return union((max(a, c), min(b, d)) for a, b in left for c, d in right)


def disks(g, offsets, cfg=C):
    """某辅助视图的一组匹配圆盘在参考射线上的原像，视图内先取并。"""
    gg = g @ g
    bands = []
    for y in offsets:
        if gg == 0:
            if np.linalg.norm(y) <= cfg.epsilon:
                return [(cfg.lo, cfg.hi)]
            continue
        mid = g @ y / gg
        perpendicular = y - g * mid
        slack = cfg.epsilon**2 - perpendicular @ perpendicular
        if slack >= -TOL:
            half = np.sqrt(max(0, slack) / gg)
            bands.append((max(cfg.lo, mid - half), min(cfg.hi, mid + half)))
    return union(bands)


def geometry(gradients, offsets, cfg=C):
    """可行高程集合与保守视差条件。缺测保留为空的视图。"""
    if len(gradients) <= cfg.bad or len(gradients) != len(offsets):
        return [], False
    rows, strong = [], 0
    for g, peaks in zip(gradients, offsets):
        rows.extend((a, b, 1) for a, b in disks(g, peaks, cfg))
        strong += int(np.linalg.norm(g) * cfg.budget > cfg.epsilon)
    return level_set(rows, len(gradients) - cfg.bad), strong > 2 * cfg.bad


def support(z, p, radius, mass):
    return level_set(((h - radius, h + radius, w) for h, w in zip(z, p)), mass)


def decide(core, outer, budget):
    """在内集中选到外集最远端距离最小的点。等距时选高者。"""
    if not outer:
        return np.nan, "conflict", np.nan
    if not core:
        return np.nan, "fragile", np.nan
    lo, hi = outer[0][0], outer[-1][1]
    mid = (lo + hi) / 2
    points = [min(b, max(a, mid)) for a, b in core]
    best = min(points, key=lambda h: (abs(h - mid), -h))
    radius = max(best - lo, hi - best)
    if radius > budget:
        return np.nan, "wide", radius
    return best, "ok", radius


def extract(z, weights, feasible, strong, cfg=C, mode="full"):
    """所有融合方法用同一组射线与匹配。返回 z、状态、最坏局部半径。"""
    if not strong and mode != "no_gate":
        return np.nan, "weak", np.nan
    if not feasible:
        return np.nan, "no_match", np.nan
    if mode == "geometry":
        return decide(feasible, feasible, cfg.budget)
    if weights.sum() < cfg.opacity_min:
        return np.nan, "thin", np.nan
    p = weights / weights.sum()
    if mode == "unweighted":
        bands = union((a - cfg.radius, a + cfg.radius) for a in z)
        inner = outer = intersect(feasible, bands)
    elif mode in ("full", "no_gate", "nominal"):
        delta, eta = (0, 0) if mode == "nominal" else (cfg.variation, cfg.shift)
        inner = intersect(feasible, support(z, p, cfg.radius - eta, cfg.mass + delta))
        outer = intersect(feasible, support(z, p, cfg.radius + eta, cfg.mass - delta))
    else:
        raise ValueError(mode)
    return decide(inner, outer, cfg.budget)


def single_view(z, weights, cfg=C):
    """归一化期望、由近到远的下加权中位、单点最大贡献、最大窗口贡献。"""
    names = ("mean", "median", "peak", "window")
    if weights.sum() < cfg.opacity_min:
        return dict.fromkeys(names, np.nan)
    p = weights / weights.sum()
    window = np.abs(z[:, None] - z[None, :]) <= cfg.radius
    selected = window[np.argmax(window @ p)]
    return dict(zip(names, (p @ z, z[np.searchsorted(np.cumsum(p), 0.5)],
                            z[np.argmax(p)], p[selected] @ z[selected] / p[selected].sum())))
