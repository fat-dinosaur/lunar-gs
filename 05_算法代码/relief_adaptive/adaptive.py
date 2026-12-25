"""Two-fold match evidence and shared shrinkage, no target/simulation inputs."""
import numpy as np
from scipy.ndimage import uniform_filter
from relief_inverse import refine as inverse
from relief_update import refine as forward
from relief_update.relief_update import _array

# Stable order chooses zero at a flat optimum, then the nearest corrections.
SEARCH = np.array([0.] + [a*d*.25 for d in range(1, 11) for a in (-1, 1)])
METHODS = ("initial", "curvature", "prior", "gs", "inv", "simple_gs", "simple_inv",
           "adaptive_gs", "adaptive_inv")


def _keys(t):
    i = np.floor(t).astype(np.int32)
    u = t-i
    w = (-.5*u*(1-u)**2, 1-u*u*(2.5-1.5*u), .5*u+2*u*u-1.5*u**3, -.5*u*u*(1-u))
    return i-1, w


def _pull(frame, x, y):
    # Both independent folds use only their own native raw detector samples.
    j, wx = _keys(x)
    i, wy = _keys(y)
    h, w = frame.shape
    ok = (j >= 0) & (j+3 < w) & (i >= 0) & (i+3 < h)
    out = np.zeros_like(x)
    safe_x = [(j+b).clip(0, w-1) for b in range(4)]
    for a in range(4):
        row = (i+a).clip(0, h-1)
        for b in range(4):
            out += wy[a]*wx[b]*frame[row, safe_x[b]]
    # Even a zero-weight invalid tap is excluded throughout the curve.
    return out, ok & np.isfinite(out)


def _avg(x, width=3):
    return uniform_filter(np.asarray(x, dtype=np.float64), size=width, mode="constant")


def _fold(images, init, slope, pitch, split, parity):
    y, x = np.indices(init.shape)
    height = (np.nan_to_num(init)[None]+SEARCH[:, None, None])/pitch
    valid = np.isfinite(init)
    diff = np.zeros_like(height)
    for v in range(2):
        frame = images[v]
        raw = frame[parity::2, :] if split == 1 else frame[:, parity::2]
        finite = raw[np.isfinite(raw)]
        if finite.size < 16 or np.ptp(finite) < 1.e-8:
            return np.zeros_like(diff), np.zeros_like(valid), np.zeros_like(init, dtype=int)
        low, mid, high = np.quantile(finite, [.10, .50, .90])
        if high-low < 1.e-8:
            return np.zeros_like(diff), np.zeros_like(valid), np.zeros_like(init, dtype=int)
        source = (raw-mid)*(.25/(high-low))
        uv = [x+slope[v, ..., 0]*height, y+slope[v, ..., 1]*height]
        uv[split] = (uv[split]-parity)/2.
        values, inside = _pull(source, *uv)
        valid &= inside.all(axis=0)
        diff += values if v == 0 else -values
    cost = np.where(valid, np.minimum(diff*diff, .04), 0.)
    # Point cost + nearby curves. Every fit uses only this fold's validity.
    nearby = _avg(cost, (1, 3, 3))/np.maximum(_avg(valid), 1/9)
    best = np.argmin(.6*cost+.4*nearby, axis=0)
    return cost, valid, best


def _blocks(gain, base, direct, valid):
    """Disjoint 3x3 blocks within the sliding 15x15 neighbourhood."""
    count = _avg(valid)*9.
    # Block observations with one or more valid samples are weighted by size.
    total = _avg(gain*valid)*9.
    square = total**2/np.maximum(count, 1.)
    data = np.stack((count, count**2, total, square,
                     _avg(base*valid)*9., _avg(direct*valid)*9.))
    padded = np.pad(data, ((0, 0), (6, 6), (6, 6)))
    n = len(valid)
    sums = np.zeros_like(data)
    for i in range(0, 13, 3):
        for j in range(0, 13, 3):
            sums += padded[:, i:i+n, j:j+n]
    mass, m2, sx, sx2, c0, local = sums
    support = (mass/225.).clip(0, 1)
    mass = np.maximum(mass, 1.)
    effective = mass**2/np.maximum(m2, 1.)
    mean = sx/mass
    se = np.sqrt(np.maximum(sx2/mass-mean**2, 0.)/np.maximum(effective-1, 1.))
    scale = c0/mass + .02**2
    safe = valid & (support >= .6-1.e-12)
    weight = np.where(safe, ((mean-se)/(.25*scale)).clip(0., 1.), 0.)
    simple = (safe & (local/mass > .15*scale)).astype(float)
    return dict(weight=weight, simple=simple, support=support, safe=safe,
                gain=mean, se=se, base_cost=c0/mass, same_gain=local/mass)


def evidence(images, residual_init_m, slopes, gsd_m=2.):
    """Reliability proxy for any update. Does not inspect a candidate DEM."""
    im, z, s = (_array(v, name) for v, name in (
        (images, "images"), (residual_init_m, "init"), (slopes, "slopes")))
    if (z.ndim != 2 or z.shape[0] != z.shape[1] or not 8 <= len(z) <= 256
            or im.shape != (2, *z.shape) or s.shape not in ((2, 2), (2, *z.shape, 2))
            or not np.isfinite(s).all() or not np.isfinite(gsd_m) or gsd_m <= 0
            or np.any(np.abs(z) > 60)):
        raise ValueError("expected square stereo arrays, finite slopes and valid metric")
    separation = np.abs(s[0]-s[1])
    split = int(separation.reshape(-1, 2).mean(axis=0).argmin())
    a, va, ia = _fold(im, z, s, gsd_m, split, 0)
    b, vb, ib = _fold(im, z, s, gsd_m, split, 1)

    def at(c, i):
        return np.take_along_axis(c, i[None], axis=0)[0]

    valid = va & vb & (np.linalg.norm(separation, axis=-1) > 2.e-5)
    base = .5*(a[0]+b[0])
    cross = base-.5*(at(b, ia)+at(a, ib))
    direct = base-.5*(at(a, ia)+at(b, ib))
    return _blocks(cross, base, direct, valid)


def _candidate(images, init, slopes, gsd_m, method):
    if method == "gs":
        return forward(images, init, slopes, gsd_m)
    if method == "inv":
        return inverse(images, init, slopes, gsd_m, method="pair", kernel="sinc")
    raise ValueError("method must be inv or gs")


def _update(initial, candidate, weight):
    return initial+weight*np.clip(candidate-initial, -2.5, 2.5)


def refine(images, residual_init_m, slopes, gsd_m=2., *, method="inv", device="cpu"):
    """Shared gate, fixed 40-step solver. Heights and deltas in metres."""
    if str(device) != "cpu":
        raise ValueError("CPU only")
    diagnostic = evidence(images, residual_init_m, slopes, gsd_m)
    candidate = _candidate(images, residual_init_m, slopes, gsd_m, method)
    init = candidate["init_m"]
    fixed = candidate["residual_m"]
    result = _update(init, fixed, diagnostic["weight"])
    return dict(**diagnostic, init_m=init, residual_m=result, delta_m=result-init,
                candidate_m=fixed, valid=candidate["valid"])


def compare(images, init, slopes, pitch=2.):
    """All registered estimators. Same data and evidence for each method."""
    args = images, init, slopes, pitch
    d = evidence(*args)
    z = _array(init, "init")
    out = dict(initial=z, curvature=forward(*args, photo=False, anchor=0.)["residual_m"],
               prior=forward(*args, photo=False)["residual_m"])
    for method in ("gs", "inv"):
        fixed = _candidate(*args, method)["residual_m"]
        out[method] = fixed
        out["simple_"+method] = _update(z, fixed, d["simple"])
        out["adaptive_"+method] = _update(z, fixed, d["weight"])
    return {k: out[k] for k in METHODS} | d
