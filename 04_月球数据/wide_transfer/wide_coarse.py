"""E007 sparse geodetic query. No image, truth or SPICE files opened here."""
from pathlib import Path
import sys
import hashlib
import json

HERE = Path(__file__).resolve().parent
TIES = HERE.parent/"wide_ties"
PLAN_HASH = "219333231a1619e3a7feb021debe0bc253c1f01373c05c1937c026fbf96ff290"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if digest(HERE/"plan.json") != PLAN_HASH:
    raise RuntimeError("modified transfer plan")
PLAN = json.loads((HERE/"plan.json").read_bytes())
for name in ("match", "rays"):
    if digest(TIES/("wide_"+name+".py")) != PLAN[name+"_sha256"]:
        raise RuntimeError("unverified sparse dependency")
sys.path.insert(0, str(TIES))
try:
    import wide_match as wm
    import wide_rays as wr
finally:
    sys.path.pop(0)
if any(Path(m.__file__).resolve().parent != TIES for m in (wm, wr)):
    raise ImportError("different sparse modules")
np, cv, single_cpu = wm.np, wm.cv, wm.single_cpu
from scipy.spatial import ConvexHull, QhullError, cKDTree

PIDS = tuple(PLAN["pids"])
R = 1737400.
RADII = (80, 140, 220, 340, 500)


def _basis(lon, lat):
    if not np.isfinite([lon, lat]).all() or abs(lat) >= 90:
        raise ValueError("require finite geocentric longitude and non-polar latitude")
    a, b = np.deg2rad([lon, lat])
    east = np.array([-np.sin(a), np.cos(a), 0.])
    up = np.array([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)])
    return np.column_stack([east, np.cross(up, east), up])


def _warp(cam0, cam1, basis, img, valid):
    """Orient the second frame only, without predicting image translation or disparity."""
    origin = R*basis[:, 2]

    def jac(cam):
        return np.array([np.subtract(cam.project(origin+4*v), cam.project(origin-4*v))/8.
                         for v in basis[:, :2].T]).T

    J = jac(cam0)@np.linalg.inv(jac(cam1))
    height, width = img.shape
    center = (np.array([width, height])-1)*.5
    half = np.ceil(np.abs(J)@center)+1
    size = tuple(int(n) for n in 2*half+1)
    transform = np.column_stack([J, half-J@center])
    # Invalid pixels never contribute to valid output intensities.
    weight = cv.warpAffine(valid.astype(np.float32), transform, size, flags=cv.INTER_LINEAR)
    image = cv.warpAffine(np.where(valid, img, 0.).astype(np.float32), transform, size,
                          flags=cv.INTER_LINEAR)
    return image, weight >= 1., cv.invertAffineTransform(transform)


def _dedup(t):
    if not len(t):
        return t
    keep = []
    blocked = np.zeros(len(t), bool)
    trees = [cKDTree(t[:, i:i+2]) for i in (0, 2)]
    for k in np.argsort(-t[:, 4], kind="stable"):
        if not blocked[k]:
            keep.append(k)
            for i, tree in zip((0, 2), trees):
                blocked[tree.query_ball_point(t[k, i:i+2], 5., workers=1)] = True
    return t[keep]


def _match(cameras, basis, images, mask, diag):
    a, b = images
    first = wm.match_strips(a, b, *mask)
    rotated, valid, inv = _warp(*cameras, basis, b, mask[1])
    second = wm.match_strips(a, rotated, mask[0], valid)
    ties = second["ties"].copy()
    ties[:, 2:4] = ties[:, 2:4]@inv[:, :2].T+inv[:, 2]
    merged = _dedup(np.vstack([first["ties"], ties]))
    diag.update(native_status=first["status"], oriented_status=second["status"],
                native_n=len(first["ties"]), oriented_n=len(ties), merged_n=len(merged))
    return merged


def _rays(cameras, uv, delta):
    # The camera pair is anchored at the first observation. Do not use the D1 symmetric gauge.
    at = uv.copy()
    at[:, 3] -= delta
    return wr._intersections(cameras, at, 0.)


def _root(cameras, uv, at, gap):
    derivative = (_rays(cameras, uv, at+1.)[1]-_rays(cameras, uv, at-1.)[1])/2.
    derivative[abs(derivative) < .001] = np.nan
    return at-gap/derivative, derivative


def _nmad(x):
    return float(1.4826*np.median(abs(x-np.median(x))))


def _solve(cameras, ties, line0, diag):
    if not wm.supported(ties):
        return "few_spatial_matches", None
    uv = ties[:, :4]+[0., line0[0], 0., line0[1]]
    raw = _rays(cameras, uv, 0.)[1]
    est, _ = _root(cameras, uv, 0., raw)
    if np.isfinite(est).sum() < 16:
        return "few_forward_rays", None
    seed = np.nanmedian(est)
    if abs(seed) > 32:
        return "line_out_of_range", None
    est, derivative = _root(cameras, uv, seed, _rays(cameras, uv, seed)[1])
    good = np.isfinite(est) & np.isfinite(raw)
    if good.sum() < 16:
        return "few_stable_rays", None
    delta = float(np.median(est[good]))
    if abs(delta) > 32:
        return "line_out_of_range", None
    split = np.median(uv[good, 0])
    halves = [est[good & m] for m in (uv[:, 0] < split, uv[:, 0] >= split)]
    if min(map(len, halves)) < 6:
        return "few_half_rays", None
    left, right = [float(np.median(h)) for h in halves]
    diag.update(left_px=left, right_px=right, half_diff_px=abs(left-right))
    if abs(left-right) > 2:
        return "inconsistent_halves", None
    xyz, gap, angle = _rays(cameras, uv, delta)
    residual = -gap/derivative
    keep = good & np.isfinite(residual) & (abs(residual) <= 1.5)
    diag["inliers"] = int(keep.sum())
    if keep.mean() < .6 or not wm.supported(ties[keep]):
        return "weak_ray_support", None
    diag.update(line_delta_px=delta, line_nmad_px=_nmad(residual[keep]),
                line_abs_p90_px=float(np.quantile(abs(residual[keep]), .9)),
                raw_gap_med_m=float(np.median(abs(raw[keep]))),
                gap_med_m=float(np.median(abs(gap[keep]))),
                angle_med_deg=float(np.median(angle[keep])))
    return "ok", (xyz[keep], residual[keep])


def _fit(xy, h, line, radius):
    r = np.linalg.norm(xy, axis=1)
    take = r <= radius
    n = int(take.sum())
    fit = dict(radius_m=radius, n=n, supported=False, status="few_neighbors")
    if n < 8:
        return fit
    xy, h, line, r = xy[take], h[take], line[take], r[take]
    quadrants = len(np.unique(2*(xy[:, 0] >= 0)+(xy[:, 1] >= 0)))
    fit.update(nearest_m=float(r.min()), quadrants=quadrants)
    if r.min() > 160 or quadrants < 3:
        fit["status"] = "poor_coverage"
        return fit
    try:
        boundary = ConvexHull(xy).equations
    except QhullError:
        fit["status"] = "degenerate_hull"
        return fit
    if boundary[:, -1].max() > 1e-8:
        fit["status"] = "outside_hull"
        return fit
    fit["supported"] = True
    design = np.column_stack([np.ones(n), xy])
    prior = np.exp(-2*(r/radius)**2)
    weights = prior
    for _ in range(6):
        w = np.sqrt(weights)
        beta = np.linalg.lstsq(w[:, None]*design, w*h, rcond=None)[0]
        res = h-design@beta
        sigma = _nmad(res)
        limit = 1.345*max(.5, sigma)
        weights = prior*limit/np.maximum(abs(res), limit)
    # Require both sides of a putative layer boundary to have material support.
    minimum = max(2, int(np.ceil(.2*n)))
    gaps = np.diff(np.sort(res))[minimum-1:n-minimum]
    jump = float(np.max(gaps))
    med = float(np.median(abs(res)))
    p75 = float(np.quantile(abs(res), .75, method="inverted_cdf"))
    slope = float(np.linalg.norm(beta[1:]))
    row = float(np.median(line))
    status = "ok"
    if jump > 20 or med > 12 or p75 > 24:
        status = "mixed_support"
    elif sigma > 12:
        status = "large_scatter"
    elif slope > 1:
        status = "steep_fit"
    elif abs(row) > .75:
        status = "local_line_mismatch"
    fit.update(status=status, plane_intercept_m=float(beta[0]), gradient_en=beta[1:].tolist(),
               height_span_m=float(np.ptp(h)), relief_p90_p10_m=float(np.ptp(np.quantile(h, [.1, .9]))),
               nmad_m=sigma, median_abs_m=med, p75_abs_m=p75, residual_gap_m=jump,
               line_med_px=row, line_nmad_px=_nmad(line))
    return fit


def _estimate(xyz, residual, basis, diag):
    # Central projection of angular offsets onto the tangent plane, independent of point radii.
    local = xyz@basis
    near = local[:, 2] > 0
    xy = R*local[near, :2]/local[near, 2:3]
    h = np.linalg.norm(xyz[near], axis=1)-R
    fits = [_fit(xy, h, residual[near], r) for r in RADII]
    diag["fits"] = fits
    if len(xy):
        diag["nearest_m"] = float(np.linalg.norm(xy, axis=1).min())
    available = [f for f in fits if f["supported"]]
    if not available:
        return "no_local_support", None
    best = available[0]
    diag["selected_radius_m"] = best["radius_m"]
    if best["status"] != "ok":
        return best["status"], None
    if len(available) > 1 and available[1]["status"] == "ok":
        diff = abs(best["plane_intercept_m"]-available[1]["plane_intercept_m"])
        diag["next_radius_difference_m"] = diff
        if diff > 25:
            return "scale_mismatch", None
    return "ok", best


def _center(cameras, xyz, delta, line0, mask):
    projected = []
    for i, cam in enumerate(cameras):
        try:
            u, v = cam.project(xyz)
        except ValueError:
            return None
        y = v+delta*i-line0[i]
        if not (cam.inside(u, v) and 0 <= u < 5063 and 0 <= y < 399
                and (cam.pose(v)[0]-xyz)@xyz > 0):
            return None
        x0, y0 = int(u), int(y)
        if not mask[i, y0:y0+2, x0:x0+2].all():
            return None
        projected.append([float(u), float(y)])
    return projected


def coarse(cams, lon, lat, images, line0):
    """Return status, candidates (zero or one) and diagnostics. East longitude, north latitude.

    Pass open E007 cameras, two native 400x5064 floating I/F strips (NaN invalid),
    and integer first lines. No height seeds. A positive line_delta_px means that
    the observed second line is larger than the nominal projected second line.
    """
    cameras = tuple(cams[pid] for pid in PIDS)
    strips = np.asarray(images)
    first = np.asarray(line0)
    if strips.shape != (2, 400, 5064) or strips.dtype.kind != "f":
        raise ValueError("expected two 400x5064 floating strips")
    if first.shape != (2,) or first.dtype.kind not in "iu" or any(
            int(k) < 0 or int(k)+400 > c.nl for k, c in zip(first, cameras)):
        raise ValueError("invalid first lines")
    if any(tuple(c.span) != (40, 5040) for c in cameras):
        raise ValueError("require E007 left NAC science columns")
    diag = {}
    out = dict(status="no_features", candidates=[], diagnostics=diag)
    with single_cpu():
        basis = _basis(float(lon), float(lat))
        valid = np.isfinite(strips)
        valid[:, :, :40] = valid[:, :, 5040:] = False
        if not all(v.any() for v in valid):
            return out
        try:
            ties = _match(cameras, basis, strips, valid, diag)
        except (ValueError, np.linalg.LinAlgError):
            out["status"] = "unprojectable_frame"
            return out
        out["status"], sparse = _solve(cameras, ties, first, diag)
        if sparse is None:
            return out
        out["status"], best = _estimate(*sparse, basis, diag)
        if best is None:
            return out
        delta = diag["line_delta_px"]
        h = best["plane_intercept_m"]
        projected = _center(cameras, (R+h)*basis[:, 2], delta, first, valid)
        if projected is None:
            out["status"] = "invalid_projected_center"
            return out
        out["candidates"].append(dict(height_m=h, line_delta_px=delta,
                                      native_crop_xy=projected, support=best))
    return out
