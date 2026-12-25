"""Local subpixel ties and relative line error from static 2-D image pairs."""
from numbers import Integral, Real

import numpy as np
from scipy.ndimage import map_coordinates


def _image(values):
    x = np.asarray(values)
    if (np.ma.isMaskedArray(values) or x.ndim != 2 or min(x.shape) < 8
            or x.dtype.kind not in "fiu" or np.isinf(x).any()):
        raise ValueError("expected a real 2-D intensity image, NaN marks missing data")
    return x.astype(float, copy=False)


def _vectors(values, n, name):
    v = np.asarray(values)
    if (np.ma.isMaskedArray(values) or v.dtype.kind not in "fiu"
            or v.shape not in ((2,), (n, 2)) or not np.isfinite(v).all()):
        raise ValueError(f"{name} must have shape (2,) or (N,2)")
    return np.broadcast_to(v.astype(float), (n, 2)).copy()


def _int(value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"expected integer >= {minimum}")
    return int(value)


def _sample(image, center, grid):
    # Cubic B-spline with raw intensities as coefficients. This is a bounded
    # positive smoothing filter, identical on both sides. No global prefilter.
    xy = grid+center
    if (xy[..., 0].min() < 1.01 or xy[..., 1].min() < 1.01
            or xy[..., 0].max() > image.shape[1]-2.01
            or xy[..., 1].max() > image.shape[0]-2.01):
        return None
    yx = np.moveaxis(xy[..., ::-1], -1, 0)
    patch = map_coordinates(image, yx, order=3, prefilter=False, mode="constant", cval=np.nan)
    return patch if np.isfinite(patch).all() else None


def _grid(rx, ry):
    y, x = np.mgrid[-ry:ry+1, -rx:rx+1]
    return np.stack((x, y), axis=-1).astype(float)


def _offset(left, middle, right):
    curvature = 2*middle-left-right
    return 0. if curvature <= 1.e-12 else np.clip((right-left)/(2*curvature), -0.5, 0.5)


def _peak(a, b, point, guess, grid, search, gated):
    rx, ry = search
    r = grid.shape[0]//2
    ref = _sample(a, point, grid)
    strip = _sample(b, point+guess, _grid(r+rx, r+ry))
    if ref is None or strip is None:
        return "support"
    ref_sd = ref.std()
    if ref_sd <= 1.e-10*max(1., abs(ref.mean())):
        return "flat"
    ref = (ref-ref.mean())/ref_sd
    windows = np.lib.stride_tricks.sliding_window_view(strip, ref.shape)
    offsets = windows.mean(axis=(2, 3))
    dev = windows-offsets[:, :, None, None]
    sigma = np.sqrt((dev*dev).mean(axis=(2, 3)))
    scores = np.divide((dev*ref).mean(axis=(2, 3)), sigma, out=np.full_like(sigma, -2.),
                       where=sigma > 1.e-10*np.maximum(1., np.abs(offsets)))
    iy, ix = np.unravel_index(np.argmax(scores), scores.shape)
    peak = scores[iy, ix]
    if peak < -1.1:
        return "flat"
    shifts = _grid(rx, ry)
    distance = np.abs(shifts-shifts[iy, ix]).max(axis=-1)
    alternate = np.max(scores[distance >= 2])
    gap = peak-alternate
    boundary = ix in (0, 2*rx) or iy in (0, 2*ry)
    if gated:
        if boundary:
            return "edge"
        if peak < 0.62:
            return "weak"
        if gap < 0.060:
            return "ambiguous"
    shift = shifts[iy, ix].copy()
    if 0 < ix < 2*rx:
        shift[0] += _offset(scores[iy, ix-1], peak, scores[iy, ix+1])
    if 0 < iy < 2*ry:
        shift[1] += _offset(scores[iy-1, ix], peak, scores[iy+1, ix])
    return dict(shift=shift, ref=ref.ravel(), gain=sigma[iy, ix], bias=offsets[iy, ix],
                peak=float(peak), gap=float(gap))


def _refine(image, center, e, grid, hit, affine):
    r = grid.shape[0]//2
    u = grid.reshape(-1, 2)
    local = u/r
    taper = np.exp(-0.5*(local*local).sum(axis=1)/0.58**2)
    ref = hit["ref"]
    state = np.array([*hit["shift"], 1., 0.] + ([0., 0.] if affine else []))
    for loop in range(17):
        xy = u+state[:2]
        if affine:
            xy += (local @ state[4:])[:, None]*e
        obs = _sample(image, center, xy)
        if obs is None:
            return "support"
        obs = (obs-hit["bias"])/hit["gain"]
        diff = obs-state[2]*ref-state[3]
        # Robust scale remains in units of measured local contrast.
        scale = max(0.025, np.median(np.abs(diff-np.median(diff)))/0.67449)
        weight = taper/(1+(diff/(2.5*scale))**2)
        grad = []
        for direction in np.eye(2):
            step = 0.002*direction
            plus, minus = _sample(image, center, xy+step), _sample(image, center, xy-step)
            if plus is None or minus is None:
                return "support"
            grad.append((plus-minus)/(0.004*hit["gain"]))
        jac = np.column_stack((*grad, -ref, -np.ones_like(ref)))
        if affine:
            jac = np.column_stack((jac, (jac[:, :2] @ e)[:, None]*local))
        normal = (jac.T*weight) @ jac
        try:
            inverse = np.linalg.inv(normal)
        except np.linalg.LinAlgError:
            return "rank"
        step = -inverse @ (jac.T @ (weight*diff))
        if not np.isfinite(step).all():
            return "rank"
        if np.linalg.norm(step) <= 1.e-4 or loop == 16:
            break
        state += step/max(1., np.max(np.abs(step))/0.80)
        if (np.any(np.abs(state[:2]-hit["shift"]) > 1.6)
                or (affine and np.linalg.norm(state[4:]) > 0.45*r)):
            return "deformation"
    if np.linalg.norm(step) > 0.04:
        return "unstable"
    if not (0.35 < state[2] < 2.5) or scale > 0.48:
        return "radiometry"
    covariance = scale*scale*(inverse[:2, :2]+inverse[:2, :2].T)/2
    values = np.linalg.eigvalsh(covariance)
    if values[0] <= 0 or values[1] > 0.22**2 or values[0] < 0.01*values[1]:
        return "aperture"
    return dict(shift=state[:2], covariance=covariance, scale=scale,
                slope=state[4:]/r if affine else np.zeros(2))


def _match(a, b, point, guess, e, n, grid, search, method):
    hit = _peak(a, b, point, guess, grid, search, method != "zncc")
    if isinstance(hit, str):
        return hit
    quality = np.clip(hit["peak"], 0., 1.) * max(0., hit["gap"])/(0.10+max(0., hit["gap"]))
    if method in ("zncc", "gated"):
        return dict(delta_xy=guess+hit["shift"], confidence=quality,
                    peak=hit["peak"], gap=hit["gap"])
    affine = method == "affine"
    fwd = _refine(b, point+guess, e, grid, hit, affine)
    if isinstance(fwd, str):
        return fwd
    displacement = guess+fwd["shift"]
    candidate = point+displacement
    back = _peak(b, a, candidate, -guess, grid, search, True)
    if isinstance(back, str):
        return "reverse_"+back
    rev = _refine(a, candidate-guess, e, grid, back, affine)
    if isinstance(rev, str):
        return "reverse_"+rev
    cycle = np.linalg.norm(fwd["shift"]+rev["shift"])
    if cycle > 0.40:
        return "cycle"
    cross_sd = np.sqrt(n @ fwd["covariance"] @ n)
    quality /= 1+cycle/0.20+cross_sd/0.08
    return dict(delta_xy=displacement, confidence=quality,
                peak=hit["peak"], gap=hit["gap"], cross_sd_px=cross_sd,
                cycle_px=cycle, slope_xy=fwd["slope"])


def match_pair(reference, target, *, centers_xy=None, initial_xy=(0., 0.),
               parallax_xy=(1., 0.), line_xy=(0., 1.), radius=9, search=(6, 4),
               stride=16, method="affine"):
    """Return subpixel correspondences in the target image.

    x=column, y=row, both zero-based pixel centers. Input scalars are linear
    grayscale; encode missing data as NaN. centers_xy has shape [N,2]. The
    other xy inputs have shape [2] or [N,2]. initial_xy maps each reference
    center to a coarse target location. Search radii are additional integer
    pixel offsets. parallax_xy is the local height displacement direction.
    line_xy is target pixel motion per positive native line of relative error.

    delta_xy is target_xy-reference_xy. cross_px and line_px are computed
    from delta_xy-initial_xy. A line-unobservable match retains its xy and
    sets line_available=False. Rejected points have NaN shifts. confidence
    and cross_sd_px are local diagnostics, not calibrated probabilities.
    """
    a, b = _image(reference), _image(target)
    if method not in ("affine", "translation", "zncc", "gated"):
        raise ValueError("unknown matching method")
    r, pitch = _int(radius, 4), _int(stride, 1)
    if not isinstance(search, (tuple, list)) or len(search) != 2:
        raise ValueError("search=(columns, rows)")
    rx, ry = search = tuple(_int(x, 2) for x in search)
    if centers_xy is None:
        x, y = np.meshgrid(np.arange(r+rx+5, a.shape[1]-r-rx-5, pitch),
                           np.arange(r+ry+5, a.shape[0]-r-ry-5, pitch))
        centers_xy = np.column_stack((x.ravel(), y.ravel()))
    points = np.asarray(centers_xy)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("centers_xy must be [N,2]")
    count = len(points)
    points = _vectors(centers_xy, count, "centers_xy")
    prior = _vectors(initial_xy, count, "initial_xy")
    e = _vectors(parallax_xy, count, "parallax_xy")
    line = _vectors(line_xy, count, "line_xy")
    norm = np.linalg.norm(e, axis=1)
    if (norm <= 1.e-12).any():
        raise ValueError("zero parallax direction")
    e /= norm[:, None]
    n = np.column_stack((-e[:, 1], e[:, 0]))
    grid = _grid(r, r)
    valid = np.zeros(count, bool)
    out = dict(reference_xy=points, accepted=valid, confidence=np.zeros(count),
               reason=np.full(count, "ok", dtype="<U32"), initial_xy=prior,
               delta_xy=np.full((count, 2), np.nan), slope_xy=np.full((count, 2), np.nan))
    for name in ("peak", "gap", "cycle_px", "cross_sd_px"):
        out[name] = np.full(count, np.nan)
    for i in range(count):
        result = _match(a, b, points[i], prior[i], e[i], n[i], grid, search, method)
        if isinstance(result, str):
            out["reason"][i] = result
            continue
        valid[i] = True
        for key, value in result.items():
            out[key][i] = value
    residual = out["delta_xy"]-prior
    sensitivity = (n*line).sum(axis=1)
    magnitude = np.linalg.norm(line, axis=1)
    observable = valid & (magnitude > 1.e-10) & (np.abs(sensitivity) >= 0.25*magnitude)
    cross = (n*residual).sum(axis=1)
    out.update(target_xy=points+out["delta_xy"], parallel_px=(e*residual).sum(axis=1),
               cross_px=cross, line_gain=sensitivity, line_available=observable,
               line_px=np.divide(cross, sensitivity, where=observable, out=np.full(count, np.nan)))
    return out


def line_offset(ties, *, line_coord=None, at_line=None, trend=False, min_count=5):
    """Robust relative line offset, optionally with a linear trend.

    By default the trend coordinate is reference image y. Pass actual
    detector-line numbers as line_coord when fitting a pushbroom trend.
    The fitted displacement to ADD to a target sampling prediction is
    intercept + slope*(line_coord-at_line), in line units. Negate it when
    correcting observed target coordinates. Always inspect accepted first.
    """
    required = _int(min_count, 3)
    loc = ties["reference_xy"][:, 1] if line_coord is None else np.asarray(line_coord, float)
    if loc.shape != ties["line_px"].shape or not np.isfinite(loc).all():
        raise ValueError("line_coord must be a finite vector, one per center")
    if at_line is not None and (not isinstance(at_line, Real) or not np.isfinite(at_line)):
        raise ValueError("invalid at_line")
    ok = ties["line_available"] & np.isfinite(ties["line_px"])
    count = int(ok.sum())

    def failed(reason):
        return dict(accepted=False, reason=reason, count=count, inliers=0,
                    offset_px=np.nan, slope=np.nan, at_line=np.nan, scatter_px=np.nan)

    if count < required:
        return failed("insufficient")
    at = float(np.median(loc[ok]) if at_line is None else at_line)
    y, values = loc[ok]-at, ties["line_px"][ok]
    if trend and (np.ptp(y) < 6 or len(np.unique(y)) < 3):
        return failed("line_span")
    design = np.column_stack((np.ones_like(y), y)) if trend else np.ones((count, 1))
    beta = np.zeros(design.shape[1])
    beta[0] = np.median(values)
    base = np.maximum(0.10, ties["confidence"][ok])
    for _ in range(12):
        err = values-design @ beta
        scale = max(0.04, np.median(np.abs(err-np.median(err)))/0.67449)
        root = np.sqrt(base/(1+(err/(2.5*scale))**2))
        beta = np.linalg.lstsq(design*root[:, None], values*root, rcond=None)[0]
    err = values-design @ beta
    scatter = float(np.median(np.abs(err-np.median(err)))/0.67449)
    keep = np.abs(err) <= max(0.12, 3*scatter)
    if keep.sum() < required or keep.mean() < 0.60 or scatter > 0.25:
        return failed("unstable")
    if trend and (np.ptp(y[keep]) < 6 or len(np.unique(y[keep])) < 3):
        return failed("line_span")
    return dict(accepted=True, reason="ok", count=count, inliers=int(keep.sum()),
                offset_px=float(beta[0]), slope=float(beta[-1]) if trend else 0.,
                at_line=at, scatter_px=scatter)
