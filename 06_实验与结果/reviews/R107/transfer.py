"""R107. Two directed brightness channels, coordinates in metres times W.

Pure row calculations. No plane, class label, center, template or inter-scene data.
"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/name) for name in ("01_基础知识", "05_算法代码")]
from shape_evidence.outer import _inverse
from certified_patch import scan

W = 1 << 20
N = 33
BOX = 4096
STEP = W//256
H = W*4
DELTA = W//8
EDGE = np.arange(N+1, dtype=np.int64)*W-W//2
NODE = np.arange(N, dtype=np.int64)*W
SUB = 16
DENSE = np.arange((N-1)*SUB+1, dtype=np.int64)*(W//SUB)


def need(ok, reason):
    if not np.all(ok):
        raise ValueError(reason)


def ceildiv(a, d):
    return -((-a)//d)


def bounds(codes):
    """Original integer box inversion. Both channels use exactly the same inputs as scan."""
    if (type(codes) is not np.ndarray or codes.dtype != np.int32 or codes.shape != (2, N, N)
            or codes.min() < 0 or codes.max() > BOX):
        raise ValueError("two 33 by 33 integer images, 0..4096")
    return _inverse()(codes)[1]


def channels(low, high):
    scale = W//BOX
    # Axis 0 is source dark with target bright, then source bright with target dark.
    return np.stack((BOX-high, low))*scale, np.stack((BOX-low, high))*scale


def prefix(a):
    return np.concatenate((np.zeros_like(a[..., :1]), a.cumsum(-1)), axis=-1)


def guaranteed(low, high, upper):
    """Lower source mass entering E for each pair of edges (l,d), via all r >= l."""
    # U is an upper bound on F at the source edges. Unseen tail costs its full width.
    end = np.maximum(upper-EDGE[0], 0)
    j = np.minimum(end//W, N)
    total = prefix(high)
    part = np.concatenate((high, np.full_like(high[..., :1], 8*W)), axis=-1)
    gather = lambda a: np.take_along_axis(a, j[None], axis=-1)
    cost_end = gather(total)+np.minimum(end-j*W, gather(part))
    spill = np.maximum(0, cost_end[..., :, None]-total[..., None, :])
    start = 7*prefix(low)[..., None]
    net = start-9*spill
    net = np.maximum.accumulate(net[..., ::-1, :], axis=-2)[..., ::-1, :]
    return np.maximum(0, net-start)//7


def masses(lower, upper, u, v):
    # lower/upper[view, channel, row, column]. Mirroring swaps l and d.
    a = guaranteed(lower[0], upper[1], u)
    b = guaranteed(lower[1, ::-1, :, ::-1], upper[0, ::-1, :, ::-1],
                   EDGE[0]+EDGE[-1]-v[:, ::-1])
    return a, b[..., ::-1, ::-1].swapaxes(-1, -2)


def project(p, q):
    """All cuts F(p)<=q imply upper F(edge), lower inverse(edge), rounded outward."""
    # p,q have shape [rows, anchors]. m=7/9, M=9/7.
    def propagate(src, dst):
        dx = EDGE[:, None]-src[:, None, :]
        return (dst[:, None, :]+ceildiv(np.maximum(49*dx, 81*dx), 63)).min(-1)
    return propagate(p, q), inverse(p, q)


def inverse(p, q):
    dy = EDGE[:, None]-q[:, None, :]
    return (p[:, None, :]+np.minimum(49*dy, 81*dy)//63).max(-1)


def pl_pairs(a, b):
    """Sufficient same-unit-segment test by contradiction, robust for |mu|<=1/16."""
    l, d = EDGE[:, None], EDGE[None, :]
    # l+d must be odd metres. Both excursions from the midpoint fit the cell.
    fits = (((l+d) % (2*W)) == W) & (np.maximum(9*a+7*b, 7*a+9*b) <= 7*(W-DELTA))
    ids = np.nonzero(fits & (a > 0) & (b > 0))
    _, y, i, j = ids
    return y, EDGE[i]+a[ids], EDGE[j]-b[ids]


@dataclass
class Cuts:
    u: np.ndarray
    v: np.ndarray
    pl: tuple
    steps: int
    fixed: bool

    def anchors(self, piecewise):
        p = np.broadcast_to(EDGE, self.u.shape)
        y = np.broadcast_to(np.arange(len(p))[:, None], p.shape)
        fine = self.pl if piecewise else ([], [], [])
        return tuple(np.concatenate((x.ravel(), z.ravel(), np.asarray(t, dtype=np.int64)))
                     for x, z, t in zip((y, p, self.u), (y, self.v, p), fine, strict=True))


def transfer(low, high, seed, steps=12):
    """One signed direction. seed is the prior cap for effective T, in W ticks."""
    need(seed.shape == low[0].shape and seed.dtype == np.int64 and
         np.max(abs(seed)) <= H+DELTA, "invalid prior")
    lower, upper = zip(*(channels(l, h) for l, h in zip(low, high, strict=True)))
    lower, upper = np.stack(lower), np.stack(upper)
    # Seed is in multiples of 1/256 m, hence exactly bisectable.
    need(seed % 2 == 0, "seed tick")
    u, v = project(NODE-seed//2, NODE+seed//2)
    u, v = np.minimum(u, EDGE+H+DELTA), np.maximum(v, EDGE-H-DELTA)
    fixed = False
    for iteration in range(1, steps+1):
        a, b = masses(lower, upper, u, v)
        active = (a+b) > 0
        # Exact homogeneous floor of the guaranteed lengths. Skip vacuous pairs.
        cu = np.where(active, EDGE-b-7*a//9, 64*W).min((0, 3))
        cv = np.where(active, EDGE[:, None]+a+7*b//9, -64*W).max((0, 2))
        x, y = np.minimum(cu, u), np.maximum(cv, v)
        need((x >= EDGE-H-DELTA) & (y <= EDGE+H+DELTA), "inconsistent correspondence bounds")
        grid = np.broadcast_to(EDGE, u.shape)
        nu, nv = project(np.hstack((grid, y)), np.hstack((x, grid)))
        need((nu <= u) & (nv >= v), "nonmonotone iteration")
        if np.array_equal(nu, u) and np.array_equal(nv, v):
            fixed = True
            break
        u, v = nu, nv
    if not fixed:
        a, b = masses(lower, upper, u, v)
    return Cuts(u, v, pl_pairs(a, b), iteration, fixed)


def cones(seed, cuts=None, piecewise=False):
    """Lipschitz upper hull of effective signed T, sampled at 1/SUB m spacing."""
    y, j = np.indices(seed.shape)
    r, center2, price = y.ravel(), 2*NODE[j.ravel()], seed.ravel()
    if cuts is not None:
        rows, p, q = cuts.anchors(piecewise)
        r, center2, price = np.r_[r, rows], np.r_[center2, p+q], np.r_[price, q-p]
    # Exact distance transform in 1/(8W) m ticks. Clamp exterior cones to nearest endpoint.
    distance = 2*W//SUB
    arr = np.full((len(seed), len(DENSE)), 1024*W, dtype=np.int64)
    for index in (center2//distance, ceildiv(center2, distance)):
        j = np.clip(index, 0, len(DENSE)-1)
        np.minimum.at(arr, (r, j), 8*price+abs(j*distance-center2))
    x = 2*DENSE
    left = np.minimum.accumulate(arr-x, axis=1)+x
    right = np.minimum.accumulate((arr+x)[:, ::-1], axis=1)[:, ::-1]-x
    return ceildiv(np.minimum(left, right), 8)


def scan_caps(low, high, *, effective, full):
    result = scan(low, high, shift_m=(0, 0) if effective else ("1/16", "1/16"),
                  cap_m=5 if effective else 4,
                  scales=range(1, N+1) if full else (1, 2, 4, 8))
    need(not result.empty, "empty prior scan")
    lo, hi = result.envelope_m()
    return np.minimum((np.stack((hi, -lo))*W).astype(np.int64), H+DELTA if effective else H)


def raw_anchors(seed, cuts, piecewise):
    y, j = np.indices(seed.shape)
    p, q = NODE[j]-seed//2, NODE[j]+seed//2
    if cuts is None:
        return y.ravel(), p.ravel(), q.ravel()
    r, a, b = cuts.anchors(piecewise)
    return np.r_[y.ravel(), r], np.r_[p.ravel(), a], np.r_[q.ravel(), b]


def disparity(seed, cuts, piecewise, reverse):
    """Upper bound on F(p)-p, or on p-F(p) from inverse cuts, on the source grid."""
    r, p, q = raw_anchors(seed, cuts, piecewise)
    mid = q if reverse else p
    # Cone increments for signed disparity, in 1/(63W).
    pos, neg = (14, 18) if reverse else (18, 14)
    arr = np.full((len(seed), len(DENSE)), 2048*W, dtype=np.int64)
    step = W//SUB
    for idx in (mid//step, ceildiv(mid, step)):
        j = np.clip(idx, 0, len(DENSE)-1)
        dx = j*step-mid
        value = (q-p)*63+np.maximum(pos*dx, -neg*dx)
        np.minimum.at(arr, (r, j), value)
    left = np.minimum.accumulate(arr-pos*DENSE, axis=1)+pos*DENSE
    right = np.minimum.accumulate((arr+neg*DENSE)[:, ::-1], axis=1)[:, ::-1]-neg*DENSE
    return np.minimum(ceildiv(np.minimum(left, right), 63), H+DELTA)


def extrapolate(effective, physical):
    """Two interior effective samples constrain the physical endpoint without knowing shifts."""
    need(SUB == 16, "interior assumes ±1/16 m")
    dest = physical.copy()
    # On u in [k+1/16,k+15/16] the effective surface is on the same segment.
    u = effective[..., :-1].reshape(*effective.shape[:-1], N-1, SUB)
    a, b = np.triu_indices(SUB-1, 1)
    a, b = a+1, b+1
    for i in (0, 1):
        up, neg = u[i], u[1-i]
        left = ceildiv(b*up[..., a]+a*neg[..., b], b-a)
        right = ceildiv((SUB-a)*up[..., b]+(SUB-b)*neg[..., a], b-a)
        dest[i, :, :-1] = np.minimum(dest[i, :, :-1], DELTA+left.min(-1))
        dest[i, :, 1:] = np.minimum(dest[i, :, 1:], DELTA+right.min(-1))
    return dest


def slopes(cap):
    return np.stack([cones(side)[:, ::SUB] for side in cap])


@dataclass
class Envelope:
    # Each array has shape (2, rows, samples), in W ticks per metre.
    # signed upper ends of x and -x, i.e. the interval is [-a[1],a[0]].
    disparity: np.ndarray      # F(p)-p at p=0,1/16,...,32
    effective: np.ndarray      # T(u) at u=0,1/16,...,32
    height: np.ndarray         # physical H(i) at i=0,...,32


def assemble(seed, shifted, pair=None, *, piecewise=False):
    dirs = (None, None) if pair is None else pair
    signed = np.stack([disparity(seed[i], dirs[i], piecewise, i == 1) for i in range(2)])
    eff = np.minimum(H+DELTA, np.stack([cones(seed[i], dirs[i], piecewise) for i in range(2)]))
    cap = np.minimum(shifted, eff[..., ::SUB]+DELTA)
    if piecewise:
        cap = extrapolate(eff, cap)
    out = Envelope(signed, eff, slopes(cap))
    for values in (out.disparity, out.effective, out.height):
        need(values[0]+values[1] >= 0, "empty interval")
    return out


def enclose(codes, *, piecewise=True, full=False, steps=12):
    """Default E024 camera and PL height. For weaker slope-only setting use piecewise=False.

    Result is conditional. An empty interval raises ValueError. A nonempty result
    cannot establish that a common world exists or authorize a physical update.
    """
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError("use 1..100 sweeps")
    low, high = bounds(codes)
    shifted = scan_caps(low, high, effective=False, full=full)
    seed = scan_caps(low, high, effective=True, full=full)
    pair = [transfer(low[::s], high[::s], seed[i], steps) for i, s in enumerate((1, -1))]
    return assemble(seed, shifted, pair, piecewise=piecewise)
