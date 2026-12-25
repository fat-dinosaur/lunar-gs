"""R017 pre-test amendments. Preserve version one and only veto suspect peaks."""
from dataclasses import asdict

import numpy as np
from scipy.ndimage import maximum_filter

from model import UPDATES, DOMAINS, select, methods
from dense import (LEVELS, SPACING, volume, winner, local_plane, plane_images, geometry_motion)
from directions import axes, evidence, ranking, reduce, refine
from geometry import build
from sweep import Peak


def challengers(c, hh, bb, selected, limit=5):
    """Local maxima BEFORE 120 m suppression; outside a local refinement tolerance."""
    finite = np.where(np.isfinite(c), c, -np.inf)
    local = np.isfinite(c) & (c == maximum_filter(finite, size=3, mode="constant", cval=-np.inf))
    local &= ((np.abs(hh[:, None]-selected["height_m"]) > 20.) |
              (np.abs(bb[None, :]-selected["bias_px"]) > 3.))
    ix = np.flatnonzero(local)
    order = np.argsort(-c.ravel()[ix], kind="stable")[:limit]
    ij = np.transpose(np.unravel_index(ix[order], c.shape))
    return [Peak(float(hh[i]), float(bb[j]), float(c[i, j])) for i, j in ij]


def veto(q, alternatives):
    separate = [p for p in alternatives if p and (
        abs(p.height_m-q["height_m"]) > 20. or abs(p.bias_px-q["bias_px"]) > 3.)]
    if not separate:
        return "unresolved_competition", None
    gap = q["score"]-max(p.score for p in separate)
    return ("ok" if gap >= .075 else "local_competitor"), float(gap)


def search(views, strips):
    layers = [st.filtered(1.8, 6.) for st in strips]
    hh, bb = axes(False)
    c = evidence(views, layers, hh, bb, 8., 11)
    modes = {m: ranking(views, strips, c, hh, bb, m) for m in ("intensity", "balanced")}
    status, q = select(modes["intensity"], modes["balanced"])
    record = dict(status=status, modes=modes, chosen=q)
    if status == "ok":
        raw = challengers(reduce(c, "balanced"), hh, bb, q)
        rivals = [refine(views, strips, p, "balanced") for p in raw]
        status, gap = veto(q, rivals)
        record.update(status=status, raw_challengers=list(map(asdict, raw)),
                      refined_challengers=[asdict(p) if p else None for p in rivals],
                      competitor_gap=gap, chosen=q if status == "ok" else None)
    return record


def peaks(cost, levels=LEVELS):
    """Cap 12 m gap with local secondary maxima and mark adjacent ties as ambiguous."""
    z, score, gap = winner(cost, levels)
    a = np.where(np.isfinite(cost), cost, -2.)
    j = np.argmax(a, axis=0)
    local = (a == maximum_filter(a, size=(3, 1, 1), mode="constant", cval=-2.))
    dist = np.abs(np.arange(len(levels))[:, None, None]-j)
    second = np.max(np.where(local & (dist >= 2), a, -2.), axis=0)
    ties = np.any((a == score) & (dist > 0), axis=0)
    gap = np.where(ties, 0., np.minimum(gap, score-second))
    return z, score, gap


def distinct_neighbors(r, use):
    """At least sixteen distinct measured residuals. No replicated or filled neighbours."""
    padded = np.pad(np.where(use, r, np.nan), 2, constant_values=np.nan)
    groups = np.lib.stride_tricks.sliding_window_view(padded, (5, 5))
    support = use & (np.sum(np.isfinite(groups), axis=(2, 3)) >= 16)
    med = np.full_like(r, np.nan, dtype=float)
    if support.any():
        med[support] = np.nanmedian(groups[support], axis=(1, 2))
    return np.where(support & (np.abs(r-med) <= 5.), r, np.nan)


def orientation(height, plane, slopes, step=SPACING):
    """Detect exits and directly reversed triangles, not an occlusion certificate."""
    row, col = np.indices(plane.shape)
    residual = (height-plane)/step
    safe = np.isfinite(height)
    for s in slopes:
        x = col+residual*s[..., 0]
        y = row+residual*s[..., 1]
        safe &= (x >= 0) & (x <= plane.shape[1]-1) & (y >= 0) & (y <= plane.shape[0]-1)
        # A bilinear cell has an affine determinant. Its extrema are at corners.
        dx, dy = np.diff(x, axis=1), np.diff(y, axis=1)
        ex, ey = np.diff(x, axis=0), np.diff(y, axis=0)
        bad = np.zeros((height.shape[0]-1, height.shape[1]-1), dtype=bool)
        for i in (0, 1):
            for j in (0, 1):
                u, v = slice(i, height.shape[0]-1+i), slice(j, height.shape[1]-1+j)
                det = dx[u]*ey[:, v]-dy[u]*ex[:, v]
                bad |= np.isfinite(det) & (det <= 0.)
        for i in (0, 1):
            for j in (0, 1):
                safe[i:i+bad.shape[0], j:j+bad.shape[1]] &= ~bad
    return safe


def initial(views, strips, height, bias):
    c, local = volume(views, strips, height, bias)
    z, score, gap = peaks(c)
    plane, coeff = local_plane(z, score, gap)
    r = z-plane
    use = np.isfinite(r) & (score >= .32) & (np.abs(r) <= 59.) & (gap >= .025)
    resid = distinct_neighbors(r, use)
    if not np.isfinite(resid).any():
        raise ValueError("no_clean_winners")
    ref = plane+height
    images = plane_images(views, local, ref, bias)
    slopes = geometry_motion(views, ref)
    return dict(raw=z+height, peak=score, gap=gap, plane=ref, plane_offset_es=coeff,
                residual_init_m=resid, stereo=ref+resid, images=images, slopes=slopes)


def solve_pair(cams, lon, lat, strips):
    views = build(cams, lon, lat)
    result = search(views, strips)
    if result["status"] != "ok":
        return result, {}
    q = result["chosen"]
    try:
        a = initial(views, strips, q["height_m"], q["bias_px"])
    except ValueError as exc:
        if str(exc) not in DOMAINS:
            raise
        return {**result, "status": str(exc)}, {}
    b = methods(a)
    for k in ("stereo", *UPDATES):
        b[k+"_inside"] = orientation(b[k], b["plane"], b["slopes"])
        b["common"] &= b[k+"_inside"]
    result["counts"] = {k: int(b[k].sum()) for k in ("fixed", "common")}
    result["counts"]["stereo"] = int(np.isfinite(a["stereo"]).sum())
    result["counts"].update({k: int(b[k+"_usable"].sum()) for k in UPDATES})
    result["counts"].update({k+"_inside": int(b[k+"_inside"].sum()) for k in ("stereo", *UPDATES)})
    return result, b
