"""One-grid midpoint evidence. Choose a variant before examining any inputs."""
import numpy as np
from guarded_detail import bank
from guarded_detail.operators import check, need, metrics
import morph_linear as old
from . import ball, soft

METHODS = ("original", "origin", "moving", "soft_origin", "soft_moving")
CUT, TINY = old.CUT, old.TINY


def candidates(d, slopes):
    """Same set of risk proposals as E027, extended only in the soft ablation."""
    k = len(d)
    eye = np.eye(k)
    more = [t*v+(1-t)*w for i, v in enumerate(eye) for j, w in enumerate(eye)
            if i != j for t in (1/16, 1/64, 1/256, 1/1024)]
    mix = np.concatenate([bank(k), more])
    need(mix.min() >= 0 and mix.sum(1).max() <= 1.+1.e-12, "ray")
    g = old.triple(d)[:2].reshape(2, k, -1) @ d.reshape(k, -1).T
    g = (g+g.transpose(0, 2, 1))*.5
    a = slopes @ mix.T
    r = np.maximum(0., ((mix@g)*mix).sum(2))
    div = r[0]-r[1]
    cross = np.divide(2*(a[0]-a[1]), div, out=np.zeros_like(div), where=abs(div)>1.e-20)
    trial = np.clip(np.vstack((np.ones(len(mix)), cross, a[:2]/np.maximum(r, 1.e-30))), 0., 1.)
    vals = trial[None]*(2*a[:2, None]-trial[None]*r[:, None])
    best = trial[vals.min(axis=0).argmax(axis=0), np.arange(len(mix))]
    s = np.array([1., .75, .5, .25, .125, .0625, .015625])[:, None]*best
    gain = (s[None]*(2*a[:2, None]-s[None]*r[:, None])).min(axis=0)
    valid = gain >= CUT
    ok = valid & (s*a[2] > TINY)
    i, j = np.where(ok)
    order = np.argsort(-gain[ok], kind="stable")
    w = (s[i, j, None]*mix[j])[order]
    need(np.isfinite(gain).all() and np.isfinite(w).all(), "risk")
    return mix, w, float(gain.max())


def choose(b, d, slopes, top, center, lower, counts, interval):
    mix, w, risk = candidates(d, slopes)
    tests = np.vstack([np.zeros(len(d)), w])
    vals, witnesses = ball.transport(b, d, mix, slopes[2], tests, center, lower)
    need(np.isfinite(vals).all(), "transport")
    chosen = 0
    step, lb, jump, gap = np.zeros_like(b), np.zeros(2), 0., None
    for i in np.flatnonzero(vals[1:] > TINY)+1:
        weight = tests[i]
        delta = np.einsum("i,ijk->jk", weight, d)
        check(b+delta)
        cert = 2*slopes[:2]@weight-metrics(delta)
        j = float(slopes[2]@weight)
        g = min(vals[i], ball.check_witness(b+.5*delta, d, slopes[2],
                                             witnesses[i], center, lower))
        if cert.min() >= CUT and j > TINY and g > TINY:
            chosen = int(i)
            step, lb, jump, gap = delta, cert, j, float(g)
            break
    why = ("moved" if chosen else "risk" if risk < CUT else
           "alignment" if not len(w) else "gap")
    # query0 = no action. query1 = best signed action, whether or not certified.
    n = 1+int(bool(len(w)))
    query = b + .5*np.einsum("qi,ijk->qjk", tests[:n], d)
    gap_query = [min(float(vals[i]), ball.check_witness(
        p, d, slopes[2], witnesses[i], center, lower)) for i, p in enumerate(query)]
    info = dict(moved=bool(chosen), why=why, lb=lb.tolist(), alignment_lb=jump, gap_lb=gap,
                A_upper_m=top, B_gain_lb_m=jump/top,
                amp_gain_lb_m=min(jump, 2*gap)/top if chosen else 0.,
                group_delta=.05, interval=interval, max_risk=risk, signed_count=len(w),
                max_gap=float(vals[1:].max()) if len(w) else None,
                weights=tests[chosen].tolist(),
                witness=witnesses[chosen].tolist() if chosen else None,
                K_lower=lower, active=counts, query_bounds=gap_query)
    return {"plane": b, "update": b+step, "queries": query}, info


def _evaluate(y, methods):
    check(y)
    need(all(m in METHODS for m in methods), "method")
    b, d, slopes, meta = old.calibrated(y, "calibrated", old.ACTIVE)
    lo, hi = meta["interval"]
    meta["energy_raw"] -= old.power.CORRECTION
    top = old.power.upper_rms(y, lo, hi)
    need(np.isfinite(top) and top > 0., "A upper")
    result = {}
    if "original" in methods:
        out, info = old.select(b, d, slopes, meta, "strict")
        j, g = info["alignment_lb"], info["gap_lb"]
        info.update(A_upper_m=top, B_gain_lb_m=j/top,
                    amp_gain_lb_m=min(j, 2*g)/top if info["moved"] else 0.,
                    group_delta=.05)
        result["original"] = out, info
    zero = np.zeros_like(b), float(meta["energy_raw"])
    moved = ball.moving(y, lo, hi) if any(m.endswith("moving") for m in methods) else None
    for augmented in (False, True):
        names = [m for m in methods if m != "original" and m.startswith("soft_") == augmented]
        if not names:
            continue
        v, t, counts = soft.augment(y, b, d, slopes, lo, hi) if augmented else (d, slopes, [])
        for name in names:
            a, lower = moved if name.endswith("moving") else zero
            result[name] = choose(b, v, t, top, a, lower, counts, [lo, hi])
    return result


def predict(y, *, method="moving"):
    """Input float64[65,65]. Output (maps, diagnostics). No regime or truth argument."""
    return _evaluate(y, [method])[method]
