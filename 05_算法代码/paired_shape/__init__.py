"""Paired spectral directions, E027 losses and morphology, for one observed grid."""
import numpy as np
from guarded_detail.operators import check, need, remove
from morph_linear.local_metric import gram, inner
from morph_linear.contrasts import triple
from .evidence import FIXED, PAD, extend, prepare
from .split import axes

CUT = 1.e-8


def pairs(slopes, solo=False):
    """Single columns and interior points of all pairwise strictly positive intervals."""
    n = slopes.shape[1]
    first = len(FIXED)+2
    if solo:
        return np.eye(n)[[*range(first), first, n-1]]
    rays = [*np.eye(n)]
    for i in range(n):
        for j in range(i+1, n):
            # Keep unfiltered pairs for the dual witness and the risk-only diagnostic.
            ratios = [.125, .25, .5, .75, .875]
            lo, hi = 0., 1.
            for a, b in zip(slopes[:, i], slopes[:, j], strict=True):
                if a > b:
                    lo = max(lo, -b/(a-b))
                elif a < b:
                    hi = min(hi, b/(b-a))
                elif a <= 0:
                    hi = lo
                    break
            if lo < hi:
                ratios.extend(lo+(hi-lo)*np.array([.05, .25, .5, .75, .95]))
            m = np.zeros((len(ratios), n))
            m[:, i] = ratios
            m[:, j] = 1.-m[:, i]
            rays.extend(m)
    m = np.stack(rays)
    need(m.min() >= 0 and m.sum(axis=1).max() <= 1.+1.e-13, "ray")
    return m


def candidates(a, r):
    """Maximize the smaller quadratic risk bound on [0,1], then include shorter steps."""
    div = r[0]-r[1]
    cross = np.divide(2*(a[0]-a[1]), div, out=np.zeros_like(div), where=abs(div)>1.e-20)
    trial = np.clip(np.vstack([np.ones_like(div), cross, a[:2]/np.maximum(r[:2], 1.e-30)]),
                    0., 1.)
    gains = trial[None]*(2*a[:2, None]-trial[None]*r[:2, None])
    best = trial[gains.min(axis=0).argmax(axis=0), np.arange(len(div))]
    return np.array([1., .75, .5, .25, .125, .0625, .015625])[:, None]*best


def witness(energy, witness_rms2, witness_lb, mid_sq, cross):
    """E027 midpoint inequality. Each row of cross corresponds to a trial midpoint."""
    best = np.full(len(mid_sq), -np.inf)
    for eta in np.arange(1, 9)/8.:
        z = np.maximum(0., 2*eta*witness_lb-cross)
        lift = (z*z/np.maximum(witness_rms2, 1.e-18))*(witness_rms2 > 1.e-18)
        best = np.maximum(best, (1-eta)*energy+(lift.max(axis=-1)-mid_sq)/(4*eta))
    return best-PAD


def select(data, mode, goal):
    b, d, slopes, meta = data
    need(goal in ("strict", "signed") and np.isfinite(slopes).all(), "selection")
    n = len(d)
    flat = d.reshape(n, -1)
    g = triple(d).reshape(3, n, -1)@flat.T
    g = (g+g.swapaxes(-2, -1))/2
    all_rays = pairs(slopes)
    m = pairs(slopes, True) if mode == "solo" else all_rays
    a = slopes@m.T
    r = np.maximum(0., np.sum((m@g)*m, axis=-1))
    s = candidates(a, r)
    risk = s[None]*(2*a[:2, None]-s[None]*r[:2, None])
    gain = risk.min(axis=0)
    jump = s*a[2]
    ok = gain >= CUT
    # A negative determinant penalty may conflict with a nearly zero direction
    # off the probability event. Reject incoherent signed evidence, even as a witness.
    max_j = meta["A_upper_m"]*np.sqrt(np.maximum(0., np.sum((all_rays@g[2])*all_rays, axis=1)))
    coherent = bool(np.all(all_rays@slopes[2] <= max_j+PAD))
    signed = ok & (jump > PAD) & coherent
    gaps = np.full_like(gain, -np.inf)
    if goal == "strict" and signed.any():
        u, v = np.where(signed)
        p = remove(b)
        z = gram(p)
        c = inner(d, z)
        wr = np.sum((all_rays@g[2])*all_rays, axis=1)
        sig = all_rays@slopes[2]
        # Work in small blocks to bound memory even if every ray passes both gates.
        for k in range(0, len(v), 64):
            i, j = u[k:k+64], v[k:k+64]
            step = s[i, j]
            mid_sq = inner(p, z)+step*(m[j]@c)+.25*step**2*r[2, j]
            cross = (c+.5*step[:, None]*(m[j]@g[2]))@all_rays.T
            gaps[i, j] = witness(meta["energy"], wr, sig, mid_sq, cross)
    valid = signed if goal == "signed" else signed & (gaps > PAD)
    reason = ("risk" if not ok.any() else "alignment" if not signed.any() else
              "gap" if not valid.any() else "moved")
    moved = reason == "moved"
    i, j = np.unravel_index(np.where(valid, gain, -1.).argmax(), s.shape)
    weights = s[i, j]*m[j] if moved else np.zeros(n)
    change = (weights@flat).reshape(b.shape)
    out = b+change if moved else b.copy()
    check(out)
    lb = 2*(slopes[:2]@weights)-inner(triple(change)[:2], change)
    jump_lb = float(slopes[2]@weights)
    gap_lb = None
    need(weights.min() >= 0. and weights.sum() <= 1.+1.e-12, "invalid weights")
    if moved:
        need(lb.min() >= CUT and jump_lb > PAD, "gain recheck")
        if goal == "strict":
            mid = remove(b+.5*change)
            z = gram(mid)
            final = witness(meta["energy"], wr, sig, np.array([inner(mid, z)]),
                            (all_rays@inner(d, z))[None])
            gap_lb = float(min(gaps[i, j], final[0]))
            need(gap_lb > PAD, "gap recheck")
    top = meta["A_upper_m"]
    amp = 0. if not moved else None if goal == "signed" else min(jump_lb, 2*gap_lb)/top
    info = dict(meta, coherent=coherent, mode=mode, goal=goal, weights=weights.tolist(), lb=lb.tolist(),
                moved=moved, why=reason, alignment_lb=jump_lb, gap_lb=gap_lb,
                B_gain_lb_m=jump_lb/top, amp_gain_lb_m=amp, slopes=slopes.tolist())
    return {"plane": b, "update": out}, info


def predict(y, *, mode="cone", goal="strict"):
    """Fix mode and goal before evaluation. No per-case choice across calibration schemes."""
    data = prepare(y)
    trained = None if mode == "fixed" else axes(y)
    return select(extend(y, data, mode, trained), mode, goal)
