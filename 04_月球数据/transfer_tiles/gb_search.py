"""2011-only plane sweep with symmetric native line shifts. No terrain or target inputs."""
import numpy as np
from scipy.ndimage import map_coordinates

from freeze_gb import PLAN

CFG = PLAN["search"]


class TileRejected(ValueError):
    def __init__(self, code, **details):
        self.code, self.details = code, details
        super().__init__(f"{code} {details}")


def steps(triple):
    lo, hi, step = triple
    return np.arange(lo, hi+step*.25, step, dtype=float)


def patch(n):
    return (np.indices((n, n))[::-1].reshape(2, -1).T-(n-1)/2)*CFG["gsd_m"]


def zncc(first, second):
    """Last axis is the patch. Constant patches cannot win."""
    a, b = (v-v.mean(-1, keepdims=True) for v in (first, second))
    den = np.sqrt(np.einsum("...i,...i->...", a, a)*np.einsum("...i,...i->...", b, b))
    return np.divide(np.einsum("...i,...i->...", a, b), den,
                     out=np.full_like(den, -2.), where=den > 0)


def sample(strip, px, py):
    first, raw = strip
    y = py-first
    x = np.broadcast_to(px, y.shape)
    if not (np.isfinite(x).all() and np.isfinite(y).all() and
            x.min() >= 24 and x.max() < 5023 and y.min() >= 0 and y.max() < len(raw)-1):
        raise TileRejected("search_outside_strip")
    # Every 2x2 neighbour must be valid. The enclosing rectangle is stricter.
    left, right = int(np.floor(x.min())), int(np.floor(x.max()))+2
    top, bottom = int(np.floor(y.min())), int(np.floor(y.max()))+2
    data = raw[top:bottom, left:right]
    if data.min() < -32752:
        raise TileRejected("invalid_dn")
    return map_coordinates(data, [y-top, x-left], output=np.float32, order=1, prefilter=False)


def sweep(knots, images, h, shifts, xy):
    """Each knot maps (east,south,1) to native (sample,line) at that height."""
    values = np.empty((len(h), len(shifts)), float)
    for start in range(0, len(h), 24):
        sub = slice(start, start+24)
        t = (h[sub]-CFG["height_m"][0])/CFG["knot_step_m"]
        k = np.minimum(np.floor(t).astype(int), len(knots)-2)
        cam = knots[k]+(t-k)[:, None, None, None]*(knots[k+1]-knots[k])
        arrays = []
        for i, sign in ((0, 1), (1, -1)):
            uv = cam[:, i, :, :2] @ xy.T + cam[:, i, :, 2:]
            s = uv[:, 0, None, :]
            l = uv[:, 1, None, :] + sign*shifts[None, :, None]
            arrays.append(sample(images[i], s, l))
        values[sub] = zncc(*arrays)
    return values


def fit(knots, images, max_px):
    heights, offsets = steps(CFG["height_m"]), steps(CFG["line_half_offset_px"])
    corr = sweep(knots, images, heights, offsets, patch(CFG["window_n"]))
    i, j = np.unravel_index(corr.argmax(), corr.shape)
    h, shift = heights[i], offsets[j]
    other = corr[np.abs(heights-h) >= CFG["competitor_distance_m"]].max()
    score, margin = corr[i, j], corr[i, j]-other
    details = dict(coarse_m=h, coarse_delta_px=shift, ncc=score,
                   margin=margin, knot_error_px=max_px)
    if score < CFG["ncc_min"]:
        raise TileRejected("weak_ncc", **details)
    if i in (0, len(heights)-1) or j in (0, len(offsets)-1):
        raise TileRejected("boundary_peak", **details)
    if margin < CFG["min_margin"]:
        raise TileRejected("ambiguous_peak", **details)
    levels = h+steps(CFG["refine_height_m"])
    levels = levels[(levels >= heights[0]) & (levels <= heights[-1])]
    fine_shift = shift+steps(CFG["refine_half_offset_px"])
    logs, use = [], []
    for y in CFG["refine_sites_m"]:
        for x in CFG["refine_sites_m"]:
            value = sweep(knots, images, levels, fine_shift,
                          patch(CFG["refine_window_n"])+[x, y])
            k, l = np.unravel_index(value.argmax(), value.shape)
            accept = (0 < k < len(levels)-1 and value[k, l] >= CFG["refine_ncc_min"])
            logs.append(dict(east_m=x, south_m=y, h_m=levels[k], delta_px=fine_shift[l],
                             ncc=value[k, l], accepted=bool(accept)))
            if accept:
                use.append([levels[k], fine_shift[l]])
    details.update(windows=logs, n_support=len(use))
    if len(use) < CFG["refine_min_sites"]:
        raise TileRejected("no_local_consensus", **details)
    z, delta = np.median(use, axis=0)
    details.update(nmad_m=1.4826*np.median(abs(np.array(use)[:, 0]-z)))
    if details["nmad_m"] > CFG["refine_nmad_max_m"]:
        raise TileRejected("height_scatter", **details)
    return dict(height_m=z, delta_px=delta, **details)


def locate(cams, images, base, axes, derivative):
    if tuple(c.pid for c in cams) != tuple(PLAN["input"]):
        raise ValueError("only the primary 2011 pair can estimate height")
    lo, hi = CFG["height_m"][:2]
    levels = np.arange(lo, hi+1, CFG["knot_step_m"])
    knots = []
    for h in levels:
        origin = base+axes[:, 2]*h
        pair = []
        for cam in cams:
            uv = cam.project(origin)
            a = derivative(cam, origin, axes, uv)
            pair.append(np.column_stack((a[:, :2], uv)))
        knots.append(pair)
    knots = np.array(knots)
    worst = 0.
    for j, h in enumerate((levels[1:]+levels[:-1])*.5):
        p = base+axes[:, 2]*h
        for i, c in enumerate(cams):
            pred = (knots[j, i, :, 2]+knots[j+1, i, :, 2])*.5
            worst = max(worst, float(np.linalg.norm(pred-c.project(p))))
    if worst > CFG["midpoint_max_px"]:
        raise TileRejected("knot_error", knot_error_px=worst)
    return fit(knots, images, worst)
