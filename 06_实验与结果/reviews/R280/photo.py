"""Window response at fixed disparity, with explicit coverage and contrast codes."""
from types import SimpleNamespace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import minimum_filter

from source import need

# Low three bits specify the disjoint class. Upper bits are additional flags.
OK, ABSENT, MISSING, ZERO, LOW, FLAT = range(6)
DARK, HIGH = 8, 16
NAMES = ("Q", "S", "P", "minus8", "plus8")
LIGHTS = ("same", "swap")


def prepare(image):
    # The even horizontal window in the right image starts at column r-5.
    return SimpleNamespace(
        left=sliding_window_view(image.left, (11, 11)),
        right=sliding_window_view(image.right, (11, 12)),
        vl=minimum_filter(image.vl, (11, 11), mode="constant", cval=0),
        vr=minimum_filter(image.vr, (11, 12), origin=(0, -1), mode="constant", cval=0))


def sample(cam, y, x, d):
    """No integer quantization of the right half-pixel. Return scores and status."""
    n = len(y)
    rho = np.full(n, np.nan)
    state = np.full(n, ABSENT, np.uint8)
    center = x.astype(float)-d
    exists = np.isfinite(center)
    state[exists] = MISSING
    i = np.flatnonzero(exists & (center >= 5.) & (center < cam.vr.shape[1]-6)
                       & cam.vl[y, x])
    col = np.floor(center[i]).astype(int)
    keep = cam.vr[y[i], col]
    i, col = i[keep], col[keep]
    for start in range(0, len(i), 2048):
        s = slice(start, start+2048)
        ix, c = i[s], col[s]
        mix = (center[ix]-c)[:, None, None]
        row = y[ix]-5
        left = cam.left[row, x[ix]-5]
        slab = cam.right[row, c-5]
        right = (1.-mix)*slab[:, :, :-1] + mix*slab[:, :, 1:]
        ml, mr = (a.mean((1, 2)) for a in (left, right))
        lowmean = np.minimum(ml, mr)
        left -= ml[:, None, None]
        right -= mr[:, None, None]
        ll, rr, lr = (np.einsum("ijk,ijk->i", u, v) for u, v in
                      ((left, left), (right, right), (left, right)))
        sd = np.sqrt(np.minimum(ll, rr))/11.
        local = np.select([lowmean == 0, sd <= 1e-12, sd < 2/255.],
                          [ZERO, FLAT, LOW], default=OK).astype(np.uint8)
        good = sd > 1e-12
        corr = lr[good]/np.sqrt(ll[good]*rr[good])
        need((abs(corr) <= 1+1e-11).all(), "correlation out of range")
        rho[ix[good]] = np.clip(corr, -1., 1.)
        local[lowmean <= np.sqrt(4/4095.)] |= DARK
        local[sd >= 4/255.] |= HIGH
        state[ix] = local
    return rho, state


def measure(cams, ref, pred, y, x):
    rows = np.empty((2, 5, len(y)), float)
    codes = np.empty(rows.shape, np.uint8)
    q = np.where(ref.q[y, x], ref.d[y, x], np.nan)
    ds = (q, pred.s[y, x], pred.p[y, x], q-8., q+8.)
    for j, cam in enumerate(cams):
        for h, d in enumerate(ds):
            rows[j, h], codes[j, h] = sample(cam, y, x, d)
    return rows, codes


def median(a):
    return float(np.median(a)) if len(a) else None


def summarize(rho, status):
    flag = status & 7
    valid, absent, missing, zero, low, flat = map(int, np.bincount(flag, minlength=6))
    nonconstant = np.isfinite(rho)
    strict = (status & HIGH) != 0
    need(valid+low == nonconstant.sum() and ((flag[strict]) == OK).all(), "thresholds")
    v = rho[flag == OK]
    return dict(absent=absent, missing=missing, zero=zero, low=low+flat, valid=valid,
                lt03=int((v < .3).sum()), median=median(v), dark=int(np.sum((status & DARK) != 0)),
                nonflat=int(nonconstant.sum()), med_nonflat=median(rho[nonconstant]),
                strict=int(strict.sum()), med_strict=median(rho[strict]))


def compare(a, b, prefix):
    diff = a-b
    return {prefix+"_"+k:v for k, v in dict(
        med=median(diff), wins=int((diff > 1e-10).sum()),
        losses=int((diff < -1e-10).sum()), ties=int((abs(diff) <= 1e-10).sum())).items()}


def triple(scores, names, control=False):
    """Exactly matched valid cells; orientation is Q-control or method-Q."""
    out = dict(common=scores.shape[1])
    for h, name in zip(scores, names, strict=True):
        out[name+"_median"] = median(h)
        out[name+"_lt03"] = int((h < .3).sum())
    for value, name in zip(scores[1:], names[1:], strict=True):
        out.update(compare(scores[0], value, "Q_"+name) if control else
                   compare(value, scores[0], name+"_Q"))
    if control:
        out["verdict"] = "small" if out["common"] < 500 else (
            "pass" if all(out["Q_median"] > out[z+"_median"] and out["Q_"+z+"_med"] > 0
                          for z in names[1:]) else "fail")
    return out


def compare_lamps(r, valid):
    out = dict(common=int(valid.sum()))
    a = r[:, :3, valid]
    for j, label in enumerate(("S", "P"), 1):
        q, m = a[:, 0], a[:, j]
        out["Q_over_"+label] = int(((q >= .90) & (q-m >= .30)).all(axis=0).sum())
        out[label+"_over_Q"] = int(((m >= .90) & (m-q >= .30)).all(axis=0).sum())
    return out
