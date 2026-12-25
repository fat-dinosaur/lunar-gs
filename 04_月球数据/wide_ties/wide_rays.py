"""Sparse pushbroom or affine ray intersections. There is no plane or height sweep."""
from wide_match import np, single_cpu, supported
from scipy.spatial import ConvexHull, QhullError

POINTS = ("tie_index", "X_m", "Y_m", "Z_m", "height_m", "gap_m", "angle_deg",
          "line_residual_px", "raw_gap_m")


def _intersections(cameras, uv, delta):
    """e1-e0=delta (observed minus ideal). Conditional gauge e0+e1=0."""
    n = len(uv)
    cs, ds = [], []
    for i, cam in enumerate(cameras):
        centers = np.full((n, 3), np.nan)
        dirs = np.full((n, 3), np.nan)
        lines = uv[:, 2*i+1]+(.5 if i == 0 else -.5)*delta
        for j, (x, y) in enumerate(zip(uv[:, 2*i], lines)):
            if cam.inside(x, y):
                ray = cam.ray(float(x), float(y))
                centers[j] = ray.center
                dirs[j] = ray.direction
        cs.append(centers)
        ds.append(dirs/np.linalg.norm(dirs, axis=1, keepdims=True))
    u, v = ds
    diff = cs[1]-cs[0]
    dot = lambda a, b: np.einsum("ij,ij->i", a, b)
    normal = np.cross(u, v)
    sin_a = np.linalg.norm(normal, axis=1)
    cos_a = np.clip(dot(u, v), -1, 1)
    angle = np.rad2deg(np.arccos(cos_a))
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (dot(diff, u)-cos_a*dot(diff, v))/sin_a**2
        b = (cos_a*dot(diff, u)-dot(diff, v))/sin_a**2
        xyz = (cs[0]+a[:, None]*u+cs[1]+b[:, None]*v)/2
        signed = dot(diff, normal)/sin_a
    good = (a > 0) & (b > 0) & (angle >= 5) & (angle <= 175) & np.isfinite(xyz).all(axis=1)
    return xyz, np.where(good, signed, np.nan), angle


def _step(cameras, uv, at, gap):
    hi = _intersections(cameras, uv, at+1)[1]
    lo = _intersections(cameras, uv, at-1)[1]
    derivative = (hi-lo)*.5
    derivative[abs(derivative) < .001] = np.nan
    return at-gap/derivative, derivative


def _solve(ties, cameras, origins, radius_m, out):
    uv = ties[:, :4]+np.asarray(origins, float).reshape(1, 4)
    _, raw, _ = _intersections(cameras, uv, 0.)
    roots, _ = _step(cameras, uv, 0., raw)
    if np.isfinite(roots).sum() < 16:
        out["status"] = "poor_ray_geometry"
        return out
    first = np.nanmedian(roots)
    if abs(first) > 32:
        out["status"] = "line_out_of_range"
        return out
    at = _intersections(cameras, uv, first)[1]
    roots, deriv = _step(cameras, uv, first, at)
    good = np.isfinite(roots) & np.isfinite(raw)
    if good.sum() < 16:
        out["status"] = "few_stable_rays"
        return out
    delta = float(np.median(roots[good]))
    if abs(delta) > 32:
        out["status"] = "line_out_of_range"
        return out
    # Half estimates are a sensitivity check. No per-region parameters are applied.
    split = np.median(uv[good, 0])
    halves = [roots[good & mask] for mask in (uv[:, 0] < split, uv[:, 0] >= split)]
    if min(map(len, halves)) < 6:
        out["status"] = "few_half_rays"
        return out
    left, right = (float(np.median(h)) for h in halves)
    out.update(left_px=left, right_px=right, half_diff_px=abs(left-right))
    if abs(left-right) > 2.:
        out["status"] = "inconsistent_halves"
        return out
    xyz, gap, angle = _intersections(cameras, uv, delta)
    residual = -gap/deriv
    keep = good & np.isfinite(residual) & (abs(residual) <= 1.5)
    out["n_inliers"] = int(keep.sum())
    if keep.mean() < .6 or not supported(ties[keep]):
        out["status"] = "poor_ray_support"
        return out
    point = xyz[keep]
    heights = point[:, 2] if radius_m is None else np.linalg.norm(point, axis=1)-radius_m
    block = np.column_stack([np.flatnonzero(keep), point, heights, abs(gap[keep]),
                             angle[keep], residual[keep], abs(raw[keep])])
    out.update(status="ok", delta_px=delta, points=block,
               raw_gap_med_m=float(np.median(block[:, 8])),
               gap_med_m=float(np.median(block[:, 5])),
               angle_med_deg=float(np.median(block[:, 6])),
               height_med_m=float(np.median(heights)))
    return out


def triangulate_matches(matches, cam0, cam1, origins=((0, 0), (0, 0)), radius_m=1737400.):
    """Cameras must provide inside(sample,line) and ray(sample,line) in full-image indices.

    origins = two (first_sample, first_line) index pairs. Set radius_m=None only
    for Cartesian synthetic heights. Point indices reference the original ties.
    """
    out = dict(status=matches["status"], points=np.empty((0, len(POINTS))), n_inliers=0)
    if out["status"] != "ok":
        return out
    ties = np.asarray(matches["ties"], float)
    if ties.ndim != 2 or ties.shape[1] != 5 or not np.isfinite(ties).all():
        raise ValueError("invalid tie matrix")
    if not supported(ties):
        out["status"] = "insufficient_spatial_support"
        return out
    with single_cpu():
        return _solve(ties, (cam0, cam1), origins, radius_m, out)


def local_height(matches, solution, x, y, *, guard=False):
    """Local linear height in image 0 crop coordinates, guard=True adds the post hoc mixed-support veto."""
    if solution["status"] != "ok":
        return dict(status=solution["status"], n=0)
    with single_cpu():
        points = solution["points"]
        d = matches["ties"][points[:, 0].astype(int), :2]-[x, y]
        keep = np.linalg.norm(d, axis=1) <= 180.
        n = int(keep.sum())
        if n < 6:
            return dict(status="few_neighbors", n=n)
        h, d = points[keep, 4], d[keep]
        try:
            eq = ConvexHull(d).equations
        except QhullError:
            return dict(status="degenerate_hull", n=n)
        if (eq[:, -1] > 1e-8).any():
            return dict(status="outside_hull", n=n)
        design = np.column_stack([np.ones(n), d])
        weights = np.ones(n)
        for _ in range(6):
            w = np.sqrt(weights)
            beta = np.linalg.lstsq(w[:, None]*design, h*w, rcond=None)[0]
            res = h-design@beta
            mad = float(1.4826*np.median(abs(res-np.median(res))))
            limit = 1.345*max(mad, .5)
            weights = limit/np.maximum(abs(res), limit)
        if mad > 12.:
            return dict(status="large_scatter", n=n, nmad_m=mad)
        if guard:
            # D1 centered dispersion alone can be zero for two incompatible plateaus.
            median = np.median(abs(res))
            upper = np.quantile(abs(res), .75, method="inverted_cdf")
            if median > 12. or upper > 24.:
                return dict(status="mixed_support", n=n, nmad_m=mad, median_abs_m=float(median),
                            upper_abs_m=float(upper))
        return dict(status="ok", n=n, height_m=float(beta[0]), nmad_m=mad)
