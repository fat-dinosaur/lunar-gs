"""R357. Local disparity proposals from frozen camera-frame ellipsoids, CPU/NumPy.

lift(field_path, camera) returns two (height,width,2) float32 arrays, with
d = u_left - u_right and channels (dd/du, dd/dv) in px/px. Only slopes are
returned. A missing proposal (NaN pair) must not remove a candidate or a ray.
"""
from __future__ import annotations

import numpy as np

PARAMETERS = {
    "window_sigma_px": 2.0,
    "screen_blur_px2": 0.30,
    "pixel_variance_px2": 1.0/12,
    "alpha_max": 0.99,
    "alpha_min": 1.0/255,
    "transmittance_min": 1e-4,
    "coverage_min": 0.20,
    "layer_radius_px": 3.0,
    "layer_share_min": 0.75,
    "min_eigen_px2": 1e-4,
    "max_condition": 1e4,
}
_TILE_PAIRS = 250_000
_GEOMETRY = ("xyz", "scale", "quat", "alpha")


def _camera(camera):
    w, h = camera["width"], camera["height"]
    if any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer))
           or n <= 0 for n in (w, h)):
        raise ValueError("positive integer image dimensions required")
    fx, fy, cx, cy, base = (float(camera[k]) for k in ("fx", "fy", "cx", "cy", "base"))
    if not np.isfinite([fx, fy, cx, cy, base]).all() or min(fx, fy, base) <= 0:
        raise ValueError("invalid rectified camera")
    return int(w), int(h), np.array([fx, fy]), np.array([cx, cy]), fx*base


def _geometry(field_path):
    # Training lineage, appearance and stored rendered depths are not inputs.
    with np.load(field_path, allow_pickle=False) as data:
        arrays = []
        for key in _GEOMETRY:
            a = data[key]
            if a.dtype.kind != "f" or not np.isfinite(a).all():
                raise ValueError("expected finite real floating array: "+key)
            arrays.append(a.astype(np.float64, copy=False))
    xyz, scale, quat, alpha = arrays
    n = alpha.size
    if not n or [a.shape for a in arrays] != [(n, 3), (n, 3), (n, 4), (n,)]:
        raise ValueError("invalid field dimensions")
    length = np.linalg.norm(quat, axis=1)
    if (np.any(scale <= 0) or np.any(xyz[:, 2] <= 0)
            or np.any((alpha < 0) | (alpha > 1))
            or not np.allclose(length, 1, atol=2e-6, rtol=0)):
        raise ValueError("invalid depth, scales, quaternion or alpha")
    order = np.argsort(xyz[:, 2], kind="stable")
    return xyz[order], scale[order], (quat/length[:, None])[order], alpha[order]


def _rotation(q):
    # Active rotation, local to camera, scalar first.
    w, x, y, z = q.T
    return np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).reshape(-1, 3, 3)


def _project(geometry, camera):
    """Joint first-order moments in (u,v,d). The raster blur is used only for visibility."""
    xyz, scale, q, alpha = geometry
    _, _, f, pp, fb = camera
    z = xyz[:, 2]
    ray = xyz/z[:, None]
    uv, d = ray[:, :2]*f + pp, fb/z
    rot = _rotation(q)
    factor = rot*scale[:, None, :]
    # P and D are the rows of the projective Jacobian times R diag(scale).
    P = (factor[:, :2] - ray[:, :2, None]*factor[:, 2:3])*(f/z[:, None])[:, :, None]
    D = -(d/z)[:, None]*factor[:, 2]
    C = P @ P.transpose(0, 2, 1)
    c = (P @ D[:, :, None])[:, :, 0]
    # Stable Schur complement: conditional Z variance = 1/(ray^T Sigma^-1 ray).
    local = (ray[:, None, :] @ rot)[:, 0]/scale
    t = (d/z)**2 / np.sum(local*local, axis=1)
    return uv, d, z, alpha, C, c, t


def _kernels(projected, params):
    uv, d, z, alpha, C, c, t = projected
    h2 = params["window_sigma_px"]**2
    eye = np.eye(2)
    blur = C + params["screen_blur_px2"]*eye
    conic = np.linalg.inv(blur)
    Q = h2*np.linalg.inv(C+h2*eye)
    # Product of the unblurred spatial marginal with the query-centred window.
    spatial = Q @ C
    cross = (Q @ c[:, :, None])[:, :, 0]
    v0 = params["pixel_variance_px2"]
    return dict(uv=uv, d=d, z=z, alpha=alpha, conic=conic, blur=blur, Q=Q,
                spatial=spatial, cross=cross, factor=v0/(v0+t), h2=h2)


def _rectangles(k, w, h, threshold):
    # Inclusive/exclusive conservative box around alpha >= threshold.
    rad2 = 2*np.log(np.maximum(k["alpha"], threshold)/threshold)
    extent = np.sqrt(rad2[:, None]*k["blur"].diagonal(axis1=1, axis2=2))
    lower = np.floor(k["uv"]-extent).clip(0, [w, h]).astype(np.int64)
    upper = (np.ceil(k["uv"]+extent)+1).clip(0, [w, h]).astype(np.int64)
    return lower, upper


def _tiles(k, w, h, threshold, budget):
    """Split in screen space. No ray or depth list is cut by a tile boundary."""
    lo, hi = _rectangles(k, w, h, threshold)
    stack = [(0, w, 0, h, np.flatnonzero(k["alpha"] >= threshold))]
    while stack:
        x0, x1, y0, y1, idx = stack.pop()
        x = np.maximum(x0, lo[idx, 0])
        y = np.maximum(y0, lo[idx, 1])
        nx = np.maximum(0, np.minimum(x1, hi[idx, 0])-x)
        ny = np.maximum(0, np.minimum(y1, hi[idx, 1])-y)
        count = nx*ny
        valid = count > 0
        if not valid.any():
            continue
        idx = idx[valid]
        n = count[valid]
        if n.sum() > budget and (x1-x0 > 1 or y1-y0 > 1):
            if x1-x0 >= y1-y0:
                mid = (x0+x1)//2
                stack.extend([(mid, x1, y0, y1, idx), (x0, mid, y0, y1, idx)])
            else:
                mid = (y0+y1)//2
                stack.extend([(x0, x1, mid, y1, idx), (x0, x1, y0, mid, idx)])
            continue
        group = np.repeat(np.arange(len(n)), n)
        offset = np.arange(len(group)) - (np.cumsum(n)-n)[group]
        a, b = np.divmod(offset, nx[valid][group])
        yield idx[group], x[valid][group]+b, y[valid][group]+a


def _transmittance(alpha, starts, cutoff):
    """Front-to-back compositing in independent rays. Bound padding by length buckets."""
    counts = np.diff(np.r_[starts, alpha.size])
    weight = np.empty_like(alpha)
    cumulative = np.empty_like(alpha)
    bound = 1
    while bound < 2*counts.max():
        use = (counts > bound//2) & (counts <= bound)
        if np.any(use):
            offset = np.arange(bound)
            valid = offset < counts[use, None]
            ix = starts[use, None] + offset
            ix[~valid] = 0
            a = alpha[ix]
            trans = np.cumprod(1-a, axis=1)
            contrib = a.copy()
            contrib[:, 1:] *= trans[:, :-1]
            contrib[trans < cutoff] = 0
            weight[ix[valid]] = contrib[valid]
            cumulative[ix[valid]] = np.cumsum(contrib, axis=1)[valid]
        bound *= 2
    return weight, cumulative


def _visible(k, hit, width, params):
    idx, x, y = hit
    dx, dy = x-k["uv"][idx, 0], y-k["uv"][idx, 1]
    mat = k["conic"]
    r2 = mat[idx, 0, 0]*dx*dx + 2*mat[idx, 0, 1]*dx*dy + mat[idx, 1, 1]*dy*dy
    alpha = np.minimum(k["alpha"][idx]*np.exp(-.5*r2), params["alpha_max"])
    active = np.flatnonzero(alpha >= params["alpha_min"])
    if not active.size:
        return None
    pixel = y*width+x
    # Geometry is already stably sorted by increasing camera depth.
    order = active[np.argsort(pixel[active], kind="stable")]
    pixel = pixel[order]
    starts = np.r_[0, np.flatnonzero(np.diff(pixel))+1]
    w, cumulative = _transmittance(alpha[order], starts, params["transmittance_min"])
    return pixel[starts], starts, idx[order], dx[order], dy[order], w, cumulative


def _regress(values, weights, starts, params):
    """Law of total covariance. Offsets and disparities are centred for stability."""
    mx, my, md, a, b, c, gu, gv = values
    denom = np.add.reduceat(weights, starts)
    inv = 1/np.where(denom > 0, denom, 1)

    def avg(x):
        return np.add.reduceat(x*weights, starts)*inv

    x, y, d = avg(mx), avg(my), avg(md)
    xx = avg(a+mx*mx)-x*x
    xy = avg(b+mx*my)-x*y
    yy = avg(c+my*my)-y*y
    b0, b1 = avg(mx*md)-x*d, avg(my*md)-y*d
    det = xx*yy - xy*xy
    high = .5*(xx+yy+np.hypot(xx-yy, 2*xy))
    low = det/np.maximum(high, 1e-30)
    ok = ((denom > 0) & (low >= params["min_eigen_px2"])
          & (high <= params["max_condition"]*low))
    invdet = 1/np.where(ok, det, 1)

    def solve(u, v):
        return np.column_stack(((yy*u-xy*v)*invdet, (xx*v-xy*u)*invdet))

    slope = solve(avg(gu)+b0, avg(gv)+b1)
    # Same inverse, isolating the between-kernel term of the numerator.
    return slope, ok, solve(b0, b1)


def _reduce(k, vis, maps, diag, params):
    pix, starts, idx, dx, dy, weight, cumulative = vis
    z, d = k["z"][idx], k["d"][idx]
    total = np.add.reduceat(weight, starts)
    ray = np.repeat(np.arange(len(pix)), np.diff(np.r_[starts, len(idx)]))
    # Use actual contributions, not 1 - transmittance. In a half-mass tie
    # (including a one-ULP rounding difference) choose the nearer centre.
    half = np.nextafter(.5*total, 0.)
    crossing = (cumulative >= half[ray]) & (weight > 0)
    ref = np.maximum.reduceat(np.where(crossing, d, 0.), starts)
    rel = d-ref[ray]
    layer = np.where(np.abs(rel) <= params["layer_radius_px"], weight, 0.)
    share = np.add.reduceat(layer, starts)/total
    eligible = (total >= params["coverage_min"]) & (share >= params["layer_share_min"])

    # First moments of the Gaussian product, relative to the pixel and median.
    q = k["Q"]
    mx = -q[idx, 0, 0]*dx - q[idx, 0, 1]*dy
    my = -q[idx, 1, 0]*dx - q[idx, 1, 1]*dy
    gu, gv = k["cross"][idx].T
    md = rel+(gu*dx+gv*dy)/k["h2"]
    s = k["spatial"]
    values = (mx, my, md, s[idx, 0, 0], s[idx, 0, 1], s[idx, 1, 1], gu, gv)
    vol, vgood, vbetween = _regress(values, layer*k["factor"][idx], starts, params)
    abl, agood, abetween = _regress(values, layer, starts, params)
    ok = eligible & vgood & agood
    limit = np.finfo(np.float32).max
    ok &= (np.abs(vol) <= limit).all(axis=1) & (np.abs(abl) <= limit).all(axis=1)
    maps["volume"][pix[ok]] = vol[ok]
    maps["ablation"][pix[ok]] = abl[ok]
    if diag is not None:
        diag["alpha"][pix] = total
        diag["z"][pix] = np.add.reduceat(weight*z, starts)/total
        diag["share"][pix] = share
        diag["components"][pix] = np.add.reduceat((layer > 0).astype(np.int32), starts)
        diag["between_delta"][pix[ok]] = (vbetween-abetween)[ok]


def _lift(field_path, camera, diagnostic=False, budget=_TILE_PAIRS):
    cam = _camera(camera)
    w, h = cam[:2]
    params = PARAMETERS
    k = _kernels(_project(_geometry(field_path), cam), params)
    maps = {name: np.full((h*w, 2), np.nan, np.float32)
            for name in ("volume", "ablation")}
    diag = None
    if diagnostic:
        diag = {name: np.zeros(h*w, dtype=np.float64) for name in ("alpha", "z", "share")}
        diag["components"] = np.zeros(h*w, np.int32)
        diag["between_delta"] = np.full((h*w, 2), np.nan)
    for hit in _tiles(k, w, h, params["alpha_min"], budget):
        vis = _visible(k, hit, w, params)
        if vis is not None:
            _reduce(k, vis, maps, diag, params)
    maps = {key: a.reshape(h, w, 2) for key, a in maps.items()}
    if diag is not None:
        diag = {key: a.reshape(h, w, *a.shape[1:]) for key, a in diag.items()}
    return maps, diag


def lift(field_path, camera):
    """Return volume and ablation slopes at all left pixel centres. No raster file needed.

    camera is the dict in settings.json with width,height,fx,fy,cx,cy,base.
    For candidate disparity d0, use d0 + du*offset_u + dv*offset_v.
    NaN means no geometric suggestion. Never restrict the absolute hypotheses.
    """
    return _lift(field_path, camera)[0]


def lift_with_diagnostics(field_path, camera):
    """Return (maps, diagnostics); z and alpha are unfiltered CPU raster estimates."""
    return _lift(field_path, camera, diagnostic=True)
