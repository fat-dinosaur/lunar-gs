"""Translation-invariant difference graphs for residuals, no observation or generator code."""
from dataclasses import dataclass
from functools import lru_cache
from math import isqrt
import numpy as np

from shape_evidence.support import U, X, Y, CENTERS, J

# All branch graphs share the closed square [-13,13]^2. Exterior values are fixed zero.
SIDE = 27
K = SIDE*SIDE
R = np.arange(SIDE, dtype=np.int32)-13
DY, DX = np.indices((SIDE, SIDE), dtype=np.int32).reshape(2, -1)-13
CHEB = np.maximum(abs(DX), abs(DY))
D2 = DX*DX+DY*DY
FLOOR = np.minimum(13, np.array([isqrt(int(d)) for d in D2]))
CEIL = np.minimum(13, FLOOR + (FLOOR**2 < D2))
BOUNDARY = CHEB == 13
CROPS = np.stack([
    ((DY+y)*33+DX+x) for x, y in CENTERS])
EXPAND = np.stack([(np.clip(Y-y, -13, 13)+13)*SIDE + np.clip(X-x, -13, 13)+13 for x, y in CENTERS])
ORBITS = np.stack([(13+a*s)*SIDE+13+b*t for a, b in ((DX, DY), (DY, DX))
                   for s in (-1, 1) for t in (-1, 1)])
FAMILIES = {"patch": ("patch",), "trend": ("trend",), "order": ("order",),
            "bands": ("square", "round"), "core": ("square_core", "round_core")}


SUPPLEMENT = ("linear", "soft", "exact")


def _toll(kind):
    if kind not in SUPPLEMENT:
        return None
    if kind == "linear":
        return np.minimum(24, 3*(13-CHEB))
    return np.clip(4*(9-CHEB), 8 if kind == "soft" else 0, 24)


def grid_cost(trend, charge):
    """Cost in 1/64 m ticks. Rows are sources, columns destinations."""
    def d(x):
        return abs(x[:, None]-x)
    if not trend:
        return 14*(d(DX)+d(DY))
    a, b = np.minimum(abs(DX), abs(DY)), CHEB
    potential = -5*(a+b)
    fee = 24 if charge is None else np.minimum(charge[:, None], charge)
    return (np.minimum(9*(d(DX)+d(DY)), fee+9*(d(a)+d(b)))
            + potential[None, :] - potential[:, None])


@dataclass
class Graph:
    trend: bool
    enter: np.ndarray | None
    leave: np.ndarray | None
    to_leaf: np.ndarray
    to_center: np.ndarray
    fee: np.ndarray | None


def layer_indices(kind):
    if kind == "order":
        far, near = CEIL, CHEB
    else:
        near = far = FLOOR if kind.startswith("round") else CHEB
    gap = np.minimum(24, 4*np.maximum(0, 9-CHEB)) if kind.endswith("core") else np.full(K, 24)
    return near, far, gap


@lru_cache(maxsize=10)
def graph(kind):
    """Build the distance factors once. No height-dependent caches."""
    trend = kind != "patch"
    fee = _toll(kind)
    cost = grid_cost(trend, fee)
    enter = leave = None
    if kind not in ("patch", "trend") and fee is None:
        near, far, gap = layer_indices(kind)
        # f_i -> g_far(i) costs 0. g_near(i) -> f_i costs gap_i.
        enter = np.column_stack([cost[:, far == k].min(1) for k in range(14)])
        leave = np.stack([(cost[near == k]+gap[near == k, None]).min(0) for k in range(14)])
        band = np.column_stack([leave[:, far == k].min(1) for k in range(14)])
        k = np.arange(14)
        band = np.minimum(band, 12*np.maximum(0, k[:, None]-k))
        for k in range(14):
            band = np.minimum(band, band[:, [k]]+band[[k], :])
        leave = (band[:, :, None]+leave[None]).min(1)
        # All-pairs distances are needed only on the 198 requested contrasts.
        for k in range(14):
            cost = np.minimum(cost, enter[:, [k]]+leave[[k], :])
        enter, leave = enter.astype(np.int64)*U, leave.astype(np.int64)*U
    anchor, leaf = EXPAND[:, :, [16]], EXPAND[:, :, J]
    return Graph(trend, enter, leave, cost[anchor, leaf].astype(np.int64)*U,
                 cost[leaf, anchor].astype(np.int64)*U,
                 None if fee is None else fee.astype(np.int64)*U)


def _axis(x, step):
    shift = R.astype(np.int64)*step
    u = np.minimum.accumulate(x-shift, axis=-1)+shift
    return np.minimum.accumulate((u+shift)[..., ::-1], axis=-1)[..., ::-1]-shift


def close(bounds, model, reverse):
    """Min-plus closure. Reverse edges and negate to obtain the tight lower endpoint."""
    potential = (5 if reverse else -5)*(abs(DX)+abs(DY)).astype(np.int64)*U if model.trend else 0
    step = (9 if model.trend else 14)*U
    t = (bounds-potential).reshape(-1, SIDE, SIDE)
    t = _axis(_axis(t, step).transpose(0, 2, 1), step).transpose(0, 2, 1)
    out = t.reshape(-1, K)+potential
    if model.fee is not None:
        # Pay for a symmetry move either at the destination or at the source.
        out = np.minimum(out, out[:, ORBITS].min(1)+model.fee)
        src = (bounds-potential+model.fee).reshape(-1, SIDE, SIDE)
        src = _axis(_axis(src, step).transpose(0, 2, 1), step).transpose(0, 2, 1)
        out = np.minimum(out, (src.reshape(-1, K)+potential)[:, ORBITS].min(1))
    elif model.trend:
        out = np.minimum(out, out[:, ORBITS].min(1)+24*U)
    if model.enter is not None:
        enter, leave = ((model.leave.T, model.enter.T) if reverse else (model.enter, model.leave))
        g = (bounds[:, :, None]+enter[None]).min(1)
        # g_13=0 is also anchored by every f=0 at the boundary and f -> g_13.
        out = np.minimum(out, (g[:, :, None]+leave[None]).min(1))
    return out
