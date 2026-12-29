"""R333 camera, occlusion diagnostics and fixed-denominator scores.

All coordinates are zero-based pixel centres. No training modules or file I/O.
"""
from dataclasses import dataclass

import numpy as np


SHAPE = (385, 1281)
FULL = (1216, 1936)
X0, Y0 = 326, 408
CROP = np.s_[Y0:Y0+SHAPE[0], X0:X0+SHAPE[1]]
F = 2073.606492738691
CX, CY = 640.2096481323242, 192.082389831543
B = 0.30156027102057065
FB = F*B
K_FULL = np.array([[F, 0, CX+X0], [0, F, CY+Y0], [0, 0, 1.]])
BANDS = (480, 672)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def count(mask):
    return int(np.count_nonzero(mask))


def ratio(a, b):
    return float(a/b) if b else None


def finite(x):
    return float(x) if x is not None and np.isfinite(x) else None


def mean(a):
    if not a.size:
        return None
    # The raw conditional error can exceed the range of a direct sum.
    with np.errstate(over="ignore", invalid="ignore"):
        avg = float(np.mean(a, dtype=np.float64))
        if not np.isfinite(avg):
            scale = float(np.max(a))
            avg = scale*float(np.mean(a/scale))
    return finite(avg)


def mm(x):
    return finite(1000.*float(x)) if x is not None else None


def bands():
    y, x = np.ogrid[Y0:Y0+SHAPE[0], X0:X0+SHAPE[1]]
    part = {str(t): (y >= t) & (y < t+64) & (x >= 800) & (x < 1575) for t in BANDS}
    return {"pooled": np.logical_or.reduce(list(part.values())), **part}


def disparity(z, fb=FB):
    out = np.full(z.shape, np.nan)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        np.divide(fb, z, out=out, where=(z > 0) & np.isfinite(z))
    return out


def validity(z, alpha, fb=FB):
    d = disparity(z, fb)
    good = np.isfinite(d) & (d > 0)
    if alpha is None:
        return d, {"original": good}
    legal = np.isfinite(alpha) & (alpha > 0) & (alpha <= 1)
    return d, {"positive": good & legal, "half": good & legal & (alpha >= .5)}


def xyz(u, v, z):
    """Inverse of the left crop camera. z denotes axial depth, not ray length."""
    return (u-CX)*z/F, (v-CY)*z/F, z


def project_r(x, y, z):
    """Right crop image, same orientation, centre (B,0,0) in left coordinates."""
    return F*((x-B)/z)+CX, F*(y/z)+CY


@dataclass
class Scene:
    left: np.ndarray
    right: np.ndarray
    vl: np.ndarray
    vr: np.ndarray
    q: np.ndarray
    tt: np.ndarray
    z: np.ndarray
    d: np.ndarray
    original: np.ndarray  # full-frame SGBM disparity cropped, NaN for missing
    windows: dict
    fb: float = FB

    def __post_init__(self):
        shape = self.left.shape
        arrays = (self.right, self.vl, self.vr, self.q, self.tt, self.z, self.d,
                  self.original, *self.windows.values())
        require(all(x.shape == shape for x in arrays) and len(shape) == 2, "scene shape")
        require(all(x.dtype == bool for x in (self.q, self.tt, self.vl, self.vr,
                                               *self.windows.values())), "mask type")
        require("pooled" in self.windows and self.fb > 0, "windows or FB")
        for gray, valid in ((self.left, self.vl), (self.right, self.vr)):
            require(np.all(np.isfinite(gray[valid]) & (gray[valid] >= 0) &
                           (gray[valid] <= 1)), "grey range")
        d = disparity(self.z, self.fb)
        require(np.all(np.isfinite(d[self.q]) & (d[self.q] > 0)) and
                np.allclose(self.d[self.q], d[self.q], atol=1e-9, rtol=0), "Q closure")
        self.s = np.isfinite(self.original) & (self.original > 0)
        self.start = disparity(self.original, self.fb)
        require(np.array_equal(self.s, np.isfinite(self.start) & (self.start > 0)),
                "SGBM conversion")
        self.old = np.abs(self.start-self.z)
        self.fine = self.q & self.s & (self.old <= 1) & (np.abs(self.original-self.d) <= 1)
        self.coarse = self.q & self.s & (self.old > 1)

    def domains(self, window):
        q = self.q & window
        tt = q & self.tt
        return {"main": tt & self.s, "outside": tt & ~self.s, "tt": tt,
                "q_s": q & self.s, "q": q}


def summary(error, valid, mask):
    """Missing at full cost. All addresses, including rejected ones, stay in N."""
    ok = valid[mask]
    n, n_ok = ok.size, count(ok)
    e = error[mask][ok]
    require(np.isfinite(e).all() and (e >= 0).all(), "nonfinite accepted error")
    bad = count(e > 1)
    miss = n-n_ok
    capped = np.ones(n)
    capped[ok] = np.minimum(1., e)
    raw = mean(e)
    p = np.quantile(e, [.5, .95]) if n_ok else (None, None)
    return dict(n=n, answered=n_ok, missing=miss, coverage=ratio(n_ok, n),
                gt1_answered=bad, fail=bad+miss, fail_rate=ratio(bad+miss, n),
                capped_mm=mm(mean(capped)), conditional_mae_mm=mm(raw),
                complete_mae_mm=mm(raw) if miss == 0 else None, conditional_p50_mm=mm(p[0]),
                conditional_p95_mm=mm(p[1]), mm_overflow=raw is not None and mm(raw) is None)


def edges4(z, ref, valid, mask):
    """One horizontal edge from x to x+4. Never use a flattened array."""
    edge = mask[:, :-4] & mask[:, 4:]
    ok = valid[:, :-4] & valid[:, 4:]
    use = edge & ok
    # Subtract in float64, only at accepted endpoints. No imputation.
    e = np.zeros(edge.shape)
    z = np.asarray(z, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    e[use] = np.abs((z[:, 4:][use]-z[:, :-4][use]) -
                    (ref[:, 4:][use]-ref[:, :-4][use]))
    return summary(e, ok, edge)


def raw_states(z, alpha, mask, fb):
    pos = np.isfinite(z) & (z > 0)
    dv = disparity(z, fb)
    can = pos & np.isfinite(dv) & (dv > 0)
    out = dict(n=count(mask), positive_z=count(mask & pos),
               z_or_disparity_missing=count(mask & ~can))
    if alpha is not None:
        bad = ~np.isfinite(alpha) | (alpha < 0) | (alpha > 1)
        out.update(alpha_invalid=count(mask & bad), alpha_zero=count(mask & (alpha == 0)),
                   alpha_weak=count(mask & (alpha > 0) & (alpha < .5)),
                   alpha_half=count(mask & (alpha >= .5) & (alpha <= 1)),
                   valid_z_but_no_alpha=count(mask & can & (bad | (alpha == 0))),
                   valid_z_weak=count(mask & can & (alpha > 0) & (alpha < .5)))
    return out


def geometry(scene, z, d, valid, window):
    e = np.full(z.shape, np.nan)
    dp = np.full(z.shape, np.nan)
    k = valid & scene.q & window
    e[k] = np.abs(z[k]-scene.z[k])
    dp[k] = np.abs(d[k]-scene.d[k])
    fine_now = k & (e <= 1) & (dp <= 1)
    domains = scene.domains(window)

    def points(mask):
        ans = summary(e, valid, mask)
        ans["fine_hits"] = count(mask & fine_now)
        ans["fine_rate"] = ratio(ans["fine_hits"], ans["n"])
        ans["fine_lost_or_missed"] = ans["n"]-ans["fine_hits"]
        ans["conditional_mae_px"] = mean(dp[mask & valid])
        return ans

    out = {label: points(mask) for label, mask in domains.items()}
    main = domains["main"]
    fine = main & scene.fine
    coarse = main & scene.coarse
    strata = {"fine": fine, "middle": main & ~fine & ~coarse, "coarse": coarse}
    out["by_start"] = {label: points(mask) for label, mask in strata.items()}
    for group, mask in (("main", main), ("fine", fine)):
        now = out["main"] if group == "main" else out["by_start"]["fine"]
        old = summary(scene.old, scene.s, mask)
        full = now["complete_mae_mm"]
        base = old["complete_mae_mm"]
        enough = full is not None and base is not None
        now.update(delta_fail=now["fail"]-old["fail"],
                   delta_capped_mm=(now["capped_mm"]-old["capped_mm"]) if now["n"] else None,
                   delta_complete_mm=(full-base) if enough else None,
                   better=count(mask & valid & (e < scene.old)),
                   equal=count(mask & valid & (e == scene.old)),
                   worse=count(mask & valid & (e > scene.old)),
                   worse_or_missing=count(mask & ((e > scene.old) | ~valid)))
        if group == "fine":
            now["mean_protected"] = bool(enough and full <= base) if now["n"] else None
    out["x4"] = {label: edges4(z, scene.z, valid, mask)
                 for label, mask in (("main", main), ("fine", fine),
                                     ("outside", domains["outside"]), ("tt", domains["tt"]))}
    return out


def grey_loss(a, b, valid, mask):
    """Unit-cap loss per original sample. Used only for grey diagnostics."""
    ok = valid[mask]
    n, n_ok = ok.size, count(ok)
    raw = np.abs(a[mask][ok]-b[mask][ok])
    require(np.isfinite(raw).all(), "nonfinite grey error")
    cost = np.ones(n)
    cost[ok] = np.minimum(1., raw)
    return dict(n=n, answered=n_ok, missing=n-n_ok, coverage=ratio(n_ok, n),
                conditional_mae=mean(raw), capped=mean(cost))


def project_support(z, d, valid):
    """All valid cropped geometry participates, even outside Q or a score band.

    Analytic rectified projection avoids rounding vertical integer coordinates.
    Right-centre domain is closed. At exact integer x the high tap is absent.
    """
    h, w = z.shape
    col = np.arange(w)[None, :]
    u = col-d
    inside = valid & (u >= 0) & (u <= w-1)
    i = np.flatnonzero(inside)
    lo = np.floor(u.ravel()[i]).astype(np.int64)
    frac = u.ravel()[i]-lo
    lo += (i//w)*w
    hi = lo+(frac > 0)
    depths = z.ravel()[i]
    zmin = np.full(h*w, np.inf)
    np.minimum.at(zmin, lo, depths)
    np.minimum.at(zmin, hi[frac > 0], depths[frac > 0])
    win0 = depths == zmin[lo]
    win1 = (frac > 0) & (depths == zmin[hi])
    full = win0 & ((frac == 0) | win1)
    some = win0 | win1
    state = np.zeros(h*w, dtype=np.int8)
    # 0 invalid, 1 outside, 2 hidden, 3 partial, 4 front on every positive tap.
    state[valid.ravel()] = 1
    state[i] = np.where(full, 4, np.where(some, 3, 2))
    return state.reshape(z.shape), (i, lo, hi, frac, win0, win1)


def warp(scene, z, d, valid):
    """Right sampled at projected left centres; left splatted to right centres.

    No ground truth enters either projection. Rendered left appearance need not
    have the right viewing-angle dependence, so the proxy uses observed DN.
    """
    state, (i, lo, hi, frac, w0, w1) = project_support(z, d, valid)
    n = z.size
    support = np.zeros(n, dtype=bool)
    support[i] = scene.vr.ravel()[lo] & scene.vr.ravel()[hi]
    sample = np.zeros(n)
    ok = support[i]
    right = scene.right.ravel()
    sample[i[ok]] = ((1-frac[ok])*right[lo[ok]] + frac[ok]*right[hi[ok]])
    # Only fronts constrain a right destination. With an exact depth tie
    # average by positive horizontal weight, never by traversal order.
    target = np.concatenate((lo[w0], hi[w1]))
    owner = np.concatenate((i[w0], i[w1]))
    wt = np.concatenate((1-frac[w0], frac[w1]))
    mass = np.bincount(target, weights=wt, minlength=n)
    incomplete = np.zeros(n, bool)
    incomplete[target[~scene.vl.ravel()[owner]]] = True
    dest = (mass > 0) & ~incomplete
    value = np.bincount(target, weights=wt*scene.left.ravel()[owner], minlength=n)
    image = np.zeros(n)
    np.divide(value, mass, out=image, where=dest)
    return (state, support.reshape(z.shape), sample.reshape(z.shape),
            dest.reshape(z.shape), image.reshape(z.shape))


def photo(scene, z, d, valid):
    state, support, sample, dest, splat = warp(scene, z, d, valid)
    out = {"right_proxy": grey_loss(splat, scene.right, dest, scene.vr)}
    for tag, region in (("crop", scene.vl),
                        ("main", scene.vl & scene.domains(scene.windows["pooled"])["main"])):
        hist = np.bincount(state[region], minlength=5)
        labels = ("missing", "out_of_view", "hidden", "partial", "front")
        counts = {k: int(n) for k, n in zip(labels, hist)}
        counts["right_invalid_inside"] = count(region & (state >= 2) & ~support)
        # Fixed left domain. Predicted hidden/partial points are not dropped.
        out[tag] = dict(states=counts,
                        projected=grey_loss(scene.left, sample, support, region),
                        front_only=grey_loss(scene.left, sample, support & (state == 4), region))
    return out


def evaluate(scene, z=None, alpha=None, image=None):
    """One left render or the explicitly labelled SGBM baseline, no training."""
    baseline = z is None
    if baseline:
        require(alpha is None and image is None, "mixed baseline")
        z = scene.start
        d, modes = scene.original, {"original": scene.s}
    else:
        require(all(isinstance(a, np.ndarray) and a.shape == scene.q.shape and
                    a.dtype.kind in "fiu" and a.dtype.itemsize <= 8 for a in (z, alpha, image)),
                "prediction must be three real 2D arrays at the exact crop shape")
        z, alpha, image = (np.asarray(a, dtype=np.float64) for a in (z, alpha, image))
        d, modes = validity(z, alpha, scene.fb)
    windows = scene.windows
    main = scene.domains(windows["pooled"])["main"]
    out = {"kind": "SGBM" if baseline else "left_render",
           "availability": {k: raw_states(z, alpha, mask, scene.fb)
                            for k, mask in (("crop", np.ones_like(scene.q)), ("main", main),
                                            ("outside", scene.domains(windows["pooled"])["outside"]))}}
    if image is not None:
        rendered = np.isfinite(image)
        out["left_fit"] = dict(crop=grey_loss(image, scene.left, rendered, scene.vl),
                               main=grey_loss(image, scene.left, rendered, main & scene.vl),
                               out_of_unit=count(rendered & ((image < 0) | (image > 1))),
                               nonfinite=count(~rendered))
    for mode, valid in modes.items():
        out[mode] = {"depth": {name: geometry(scene, z, d, valid, mask)
                                for name, mask in windows.items()},
                     "photo": photo(scene, z, d, valid)}
    return out
