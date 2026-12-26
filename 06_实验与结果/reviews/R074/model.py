"""Independent R074 solver, in 1/256 m, for public E019 single scenes only."""
import os
import sys
from pathlib import Path
from dataclasses import dataclass
from itertools import product
from fractions import Fraction as F
from hashlib import sha256

for var in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/p) for p in ("01_基础知识", "04_月球数据", "05_算法代码")]
import numpy as np
from shape_evidence.outer import _inverse
from certified_patch import scan

Y, X = np.indices((33, 33)).reshape(2, -1)
C = list(product(range(14, 19), repeat=2))
R = np.arange(-13, 14)
DY, DX = np.indices((27, 27)).reshape(2, -1)-13
RAD = np.maximum(abs(DY), abs(DX))
TOLL = np.clip(144-16*RAD, 32, 96)
CROP = np.array([(y+DY)*33+x+DX for x, y in C])
D = np.array([np.maximum(abs(X-x), abs(Y-y)) for x, y in C])
DISK = np.array([np.flatnonzero((X-x)**2+(Y-y)**2 <= 4) for x, y in C])
RING = np.array([np.flatnonzero((d == 13) | (d == 14)) for d in D])
J = np.array([12, 20, 8, 24, 4, 28])
SIDE = (np.arange(33)[:, None]*33+J).ravel()
ANCHOR = np.repeat(np.arange(33)*33+16, 6)
METRICS = ("actual", "cert", "joint")
MODES = ("old", "gaps_fixed", "gaps", "fixed", "new")
Q = F(1, 4)


def must(ok, why):
    if not np.all(ok):
        raise AssertionError(why)


def ticks(a):
    val = (a*256).astype(np.int32)
    must(val/256 == a, "off 1/256 grid")
    return val.ravel()


def dif(v):
    return v[..., SIDE]-v[..., ANCHOR]


def digest(v):
    must((v.astype("<i2") == v).all(), "record range")
    return sha256(v.astype("<i2").tobytes()).hexdigest()


def line(u, transposed):
    """One exact row sweep for the directed step limits."""
    forward = np.where(R < 0, 56, 16)
    backward = 72-forward
    if transposed:
        forward, backward = backward, forward
    p = np.r_[0, forward[:-1].cumsum()].astype(np.int32)
    q = np.r_[0, -backward[:-1].cumsum()].astype(np.int32)
    lt = np.minimum.accumulate(u-p, axis=-1)+p
    rt = np.minimum.accumulate((u-q)[..., ::-1], axis=-1)[..., ::-1]+q
    return np.minimum(lt, rt)


def close(bounds, center, reverse):
    """Alternate grid relaxation with orbit minima; no R068 shortest-path code."""
    out = bounds.copy()
    region = CROP[center]
    ids = np.arange(len(out))[:, None]
    h = out[ids, region].reshape(-1, 27, 27)
    for _ in range(730):
        a = line(line(h, reverse).transpose(0, 2, 1), reverse).transpose(0, 2, 1)
        v = np.minimum(a, a[:, ::-1, :])
        v = np.minimum(v, v[:, :, ::-1])
        v = np.minimum(v, v.transpose(0, 2, 1))
        b = np.minimum(a, v+TOLL.reshape(27, 27))
        if np.array_equal(h, b):
            out[ids, region] = b.reshape(len(out), 729)
            return out
        h = b
    raise ArithmeticError("directed closure failed")


def endpoints(a, c, k):
    return -close(-a, k, True), close(c, k, False)


def orient(s, lo, hi):
    return np.where(s[:, None] > 0, lo, -hi), np.where(s[:, None] > 0, hi, -lo)


@dataclass
class Set:
    sign: np.ndarray
    k: np.ndarray
    a: np.ndarray
    c: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    delta: np.ndarray | None = None

    def index(self, sign, center):
        match = np.flatnonzero((self.sign == sign) & (self.k == center))
        must(len(match) == 1, "branch missing")
        return int(match[0])

    def ratios(self, action):
        num = self.sign*action[DISK[self.k]].sum(axis=1)
        cap = np.take_along_axis(self.c, DISK[self.k], axis=1).sum(axis=1)
        must((0 <= num) & (num <= cap), "disk or sign")
        must(action[RING[self.k]] == 0, "moved ring")
        return {i: F(int(n), int(m)) for i, (n, m) in enumerate(zip(num, cap)) if m}


def bounds(a, c):
    return a[:, SIDE]-c[:, ANCHOR], c[:, SIDE]-a[:, ANCHOR]


def make(s, k, a, c):
    keep = (a <= c).all(1)
    must(keep.any(), "empty outer")
    a, c = a[keep], c[keep]
    return Set(s[keep], k[keep], a, c, *bounds(a, c))


def hull(lo, hi):
    s = np.repeat(np.array([-1, 1], np.int32), 25)
    k = np.tile(np.arange(25), 2)
    a, c = orient(s, lo, hi)
    a = np.maximum(a, 0)
    c = np.where(D[k] < 13, c, np.minimum(0, c))
    keep = (a <= c).all(1)
    must(keep.any(), "impossible sign/support")
    return make(s[keep], k[keep], *endpoints(a[keep], c[keep], k[keep]))


def prune(b, gaps):
    """Simultaneous jumps to the next allowed endpoint, then redo the full closure."""
    if not gaps:
        return b
    j, p, q = np.array(gaps, dtype=np.int32).T
    lo, hi = orient(b.sign, p, q)
    a, c = b.a.copy(), b.c.copy()
    for _ in range(2*len(gaps)+1):
        low = (lo < a[:, j]) & (a[:, j] < hi)
        high = (lo < c[:, j]) & (c[:, j] < hi)
        if not low.any() and not high.any():
            return make(b.sign, b.k, a, c)
        for target, flag, val in ((a, low, hi), (c, high, lo)):
            rows, slots = np.nonzero(flag)
            target[rows, j[slots]] = val[rows, slots]
        a, c = endpoints(a, c, b.k)
    raise ArithmeticError("gap loop")


def pivot(b, lo, hi):
    """Shortest-path elimination of physical nodes, then pivot zero BEFORE shift."""
    l, h = orient(b.sign, lo, hi)
    a1, c1 = endpoints(l, h, b.k)
    # 2x2 directed distances after eliminating terrain nodes (0, d).
    r = np.minimum(32, (b.c-a1).min(1))
    t = np.minimum(32, (c1-b.a).min(1))
    ok = (a1 <= c1).all(1) & (r+t >= 0)
    must(ok.any(), "all shifts excluded")
    r, t, a1, c1 = r[ok, None], t[ok, None], a1[ok], c1[ok]
    a0, c0 = b.a[ok], b.c[ok]
    # Negative of node->d costs, and d->node costs, AFTER eliminating zero.
    p, q = np.maximum(a1, a0-r), np.minimum(c1, c0+t)
    a, c = np.maximum(a0, p-t), np.minimum(c0, q+r)
    lower, upper = bounds(p, q)
    lower = np.maximum(lower, b.lower[ok])
    upper = np.minimum(upper, b.upper[ok])
    must((a <= c).all() and (lower <= upper).all(), "pivot consistency")
    must((a+t >= l[ok]) & (a+t <= h[ok]), "lower shift")
    must((c-r >= l[ok]) & (c-r <= h[ok]), "upper shift")
    must((close(a, b.k[ok], False) == a) & (close(c, b.k[ok], False) == c), "unattainable")
    return Set(b.sign[ok], b.k[ok], a, c, lower, upper, np.hstack([-t, r]))


def solve(z, b):
    if np.ptp(b.sign):
        return np.zeros_like(z)
    sign = b.sign[0]
    # One Floyd-Warshall graph per row, anchor 33 is fixed to 0.
    cost = np.full((33, 34, 34), 100000, np.int32)
    cost[:, np.arange(34), np.arange(34)] = 0
    cost[:, 33, :33] = b.a.min(0).reshape(33, 33)
    cost[:, :33, 33] = 0
    cost[:, 16, J] = np.maximum(0, b.lower.min(0)).reshape(33, 6)
    cost[:, J, 16] = np.maximum(0, -b.upper.max(0)).reshape(33, 6)
    p = np.arange(32)
    slope = np.diff(sign*z.reshape(33, 33), axis=1)
    cost[:, p, p+1] = 64-slope
    cost[:, p+1, p] = 64+slope
    for k in range(34):
        cost = np.minimum(cost, cost[:, :, k, None]+cost[:, None, k, :])
    u = cost[:, 33, :33].ravel()
    must((u >= 0) & (u <= b.a), "point protection")
    must((dif(u) >= np.minimum(b.upper, 0)) & (dif(u) <= np.maximum(b.lower, 0)), "edge protection")
    return sign*u


def infer(codes, initial):
    """Single-scene prediction. No level, run index, center, grouping or true offset."""
    z = ticks(initial)
    _, raw = _inverse()(codes)
    scan0 = scan(*raw, shift_m=("1/16", "1/16"))
    scan1 = scan(*raw, shift_m=(0, 0), cap_m=5)
    must(not scan0.empty and not scan1.empty, "empty scan")
    gaps = [(33*y+x, p[1]-int(z[33*y+x]), q[0]-int(z[33*y+x]))
            for y, row in enumerate(scan0.rows) for x, intervals in enumerate(row)
            for p, q in zip(intervals, intervals[1:])]
    a, c = (ticks(field)-z for field in scan0.envelope_m())
    l, h = (ticks(field)-z for field in scan1.envelope_m())
    basic = hull(a, c)
    holes = prune(basic, gaps)
    shared = pivot(holes, l-4, h+4)
    v, w, u = (solve(z, b) for b in (basic, holes, shared))
    must((abs(v) <= abs(w)) & (abs(w) <= abs(u)), "nested actions")
    domains = (basic, holes, holes, shared, shared)
    actions = (v, v, w, v, u)
    rho = [min(b.ratios(act).values()) for b, act in zip(domains, actions)]
    must(rho[0] <= rho[1] <= rho[2] <= rho[4] and rho[1] <= rho[3] <= rho[4], "nested cert")
    return z, domains, actions, rho, (gaps, l-4, h+4, raw)
