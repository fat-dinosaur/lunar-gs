"""Two rectified stereo exposures to Gaussian surface elements.

The third axis points away from the observer. Depth is axial in metres.
The estimator has no training step. NaN denotes no stereo measurement.
"""
from dataclasses import dataclass

import numpy as np

from .surfel import Surface, lift


@dataclass(frozen=True)
class Camera:
    """Common rectified intrinsics in pixels. The metric baseline is positive."""
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float

    def __post_init__(self):
        params = np.asarray([self.fx, self.fy, self.cx, self.cy, self.baseline])
        if (params.shape != (5,) or params.dtype.kind not in "uif"
                or not np.isfinite(params).all() or min(self.fx, self.fy, self.baseline) <= 0):
            raise ValueError("finite camera with positive focal lengths and baseline required")


@dataclass(frozen=True)
class Field:
    """Dense pixel field. Only finite centres encode a surface."""
    anchor: np.ndarray
    moved: np.ndarray
    center: np.ndarray
    slope: np.ndarray
    precision: np.ndarray
    reliability: np.ndarray
    average: np.ndarray

    def surface(self, camera: Camera, *, row=0, col=0, select=None) -> tuple[np.ndarray, Surface]:
        """Return integer (u,v) of valid samples and their calibrated tangent Gaussians.

        row and col are crop origins in the original camera, not principal point shifts.
        Limit select to a strip to avoid materializing the whole cloud at once.
        """
        valid = np.isfinite(self.center)
        if select is not None:
            m = np.asarray(select)
            if m.shape != valid.shape or m.dtype != bool:
                raise ValueError("select must be a boolean mask the size of the field")
            valid &= m
        if not all(isinstance(x, (int, np.integer)) for x in (row, col)):
            raise ValueError("integer pixel origins required")
        if not isinstance(camera, Camera):
            raise TypeError("Camera required")
        yy, xx = np.nonzero(valid)
        uv = np.column_stack((xx + col, yy + row))
        return uv, lift(uv, self.center[valid], self.slope[valid], self.precision[valid],
                        fx=camera.fx, fy=camera.fy, cx=camera.cx, cy=camera.cy,
                        baseline=camera.baseline)


def stereo(left, right, left_ok, right_ok, *, minimum=64, count=304):
    """Single-lamp OpenCV SGBM on rectified unsigned 12-bit data.

    The returned array contains disparities in pixels, never metric depth.
    The start/count defaults reproduce the POLAR development protocol.
    This function changes no process-wide OpenCV settings.
    """
    import cv2 as cv

    arrays = [np.asarray(x) for x in (left, right, left_ok, right_ok)]
    left, right, left_ok, right_ok = arrays
    if left.ndim != 2 or not left.size or any(x.shape != left.shape for x in arrays):
        raise ValueError("nonempty, matching 2-D rasters required")
    for x in (left, right):
        if x.dtype != np.uint16 or x.max() > 4095:
            raise ValueError("12-bit DN in uint16 required")
    if left_ok.dtype != bool or right_ok.dtype != bool:
        raise ValueError("boolean geometric support required")
    if (not isinstance(minimum, int) or not isinstance(count, int)
            or isinstance(minimum, bool) or minimum < 1 or count <= 0 or count % 16
            or left.shape[1] < minimum + count + 5 or left.shape[0] < 5
            or minimum + count > 2047):
        raise ValueError("positive disparity range in steps of 16 must fit the image and int16")
    engine = cv.StereoSGBM_create(
        minDisparity=minimum, numDisparities=count, blockSize=5,
        P1=200, P2=800, preFilterCap=31, disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM,
    )
    a, b = [np.rint(255 * np.sqrt(x.astype(np.float32) / 4095)).astype(np.uint8)
            for x in (left, right)]
    d = engine.compute(a, b).astype(np.float32) / 16
    w = left.shape[1]
    xr = np.floor(np.arange(w) - d + 0.5).astype(np.int32)
    good = left_ok & (d >= minimum) & (d < minimum + count) & (xr >= 0) & (xr < w)
    good &= np.take_along_axis(right_ok, xr.clip(0, w-1), axis=1)
    d[~good] = np.nan
    return d


def _neighbours(raster, radius, pad=np.nan):
    """Yield offsets and views. No periodic edges and no duplicate samples."""
    h, w = raster.shape[:2]
    widths = [(radius, radius)] * 2 + [(0, 0)] * (raster.ndim - 2)
    x = np.pad(raster, widths, mode="constant", constant_values=pad)
    for y in range(-radius, radius + 1):
        for u in range(-radius, radius + 1):
            i, j = radius + y, radius + u
            yield u, y, x[i:i+h, j:j+w]


def _repair(d):
    hood = np.stack([v for x, y, v in _neighbours(d, 1) if x or y], axis=-1)
    hood.sort(axis=-1)  # Missing values sort last.
    n = np.isfinite(hood).sum(axis=-1, keepdims=True)
    a = np.take_along_axis(hood, np.maximum(n-1, 0)//2, axis=-1)
    b = np.take_along_axis(hood, n//2, axis=-1)
    median = (a + b) * 0.5
    near = (np.abs(hood-median) <= 1.5).sum(axis=-1)
    keep = (np.abs(hood-d[..., None]) <= 1.5).sum(axis=-1)
    median = median[..., 0]
    fix = (near >= 6) & (keep <= 1) & (np.abs(d-median) > 4)
    return np.where(fix, median, d), fix


def _disparities(first, second):
    fields = [np.asarray(first), np.asarray(second)]
    if fields[0].shape != fields[1].shape or fields[0].ndim != 2 or not fields[0].size:
        raise ValueError("matching nonempty 2-D disparities required")
    for x in fields:
        if x.dtype.kind not in "uif" or np.any(np.isinf(x)) or np.any(x < 1):
            raise ValueError("use disparities >= 1 px or NaN for absence")
    return [x.astype(float, copy=False) for x in fields]


def fit(first, second, *, repair=True, confidence=True):
    """Estimate an image-indexed plane field on the union of two stereo inputs.

    first and second are rectified disparities on the same nominal left ray grid.
    confidence controls an agreement heuristic. It carries no probability guarantee.
    For large rasters process strips with at least 4 rows of context on either
    side (5 rows if followed by readout with radius 1).
    """
    a, b = _disparities(first, second)
    seed = np.where(np.abs(a-b) <= 1, (a+b)*0.5, np.fmax(a, b))
    d, moved = _repair(seed) if repair else (seed, np.zeros(seed.shape, bool))
    live = np.isfinite(d)
    conf = np.ones_like(d)
    if confidence:
        same = (np.abs(a-d) <= 1) & (np.abs(b-d) <= 1)
        conf = np.where(moved, 0.25, np.where(same, 1., 0.5))
    conf[~live] = 0.
    # Accumulate nine sufficient statistics for a weighted affine fit.
    moments = np.zeros((9,) + d.shape, dtype=float)
    for (x, y, q), (_, _, rel) in zip(_neighbours(d, 3), _neighbours(conf, 3, 0), strict=True):
        delta = q-d
        ok = np.abs(delta) <= 2.
        weight = rel * np.exp(-(x*x+y*y)/8.) * ok
        r = np.where(ok, delta, 0.)
        for m, value in zip(moments, (1, x, y, x*x, x*y, y*y, r, x*r, y*r), strict=True):
            m += weight * value
    moments[0, ~live] = 1.
    moments[1:] /= moments[0]
    _, u, v, xx, xy, yy, r, xr, yr = moments

    # The ridge is on slope only. Anchoring the depth is a separate operation.
    s, t, w = xx-u*u+0.0625, xy-u*v, yy-v*v+0.0625
    det = s*w-t*t
    du, dv = xr-u*r, yr-v*r
    gx = (w*du-t*dv)/det
    gy = (s*dv-t*du)/det
    # Keep a positive intersection throughout the readout stencil, even at d=1.
    limit = np.minimum(0.75, d*0.15)
    factor = np.minimum(1., limit/np.maximum(1.e-14, np.hypot(gx, gy)))
    gx, gy = np.where(live, gx*factor, 0), np.where(live, gy*factor, 0)
    bound = np.minimum(.6, d*.25)
    center = d + np.clip(r-u*gx-v*gy, -bound, bound)
    average = d + np.clip(r, -bound, bound)

    # Centre-anchored support moment plus a quarter-pixel-squared floor.
    qx, qy, qxy = .25+.5*xx, .25+.5*yy, .5*xy
    scale = qx*qy-qxy*qxy
    precision = np.stack((qy, -qxy, -qxy, qx), axis=-1).reshape(*d.shape, 2, 2)
    precision /= scale[..., None, None]
    return Field(d, moved, center, np.stack((gx, gy), axis=-1), precision, conf, average)


def readout(field: Field, *, kernel="gaussian", radius=1):
    """Sample adjoining tangent planes on each ray; output disparity, not opacity.

    The rational depth factor converts left-image offsets into the plane's
    intrinsic tangent coordinates, as in surfel.intersect. Gaussian values are
    normalized here across accepted surfaces, not composited along a ray.
    """
    if kernel not in ("gaussian", "compact", "equal", "round"):
        raise ValueError("unknown kernel")
    if radius not in (0, 1, 2):
        raise ValueError("radius must be 0, 1 or 2")
    d = field.anchor
    numer = np.zeros_like(d)
    denom = np.zeros_like(d)
    P = field.precision
    values = np.stack((field.center, *np.moveaxis(field.slope, -1, 0),
                       P[..., 0, 0], P[..., 0, 1], P[..., 1, 1], field.reliability), axis=-1)
    for dx, dy, neighbour in _neighbours(values, radius):
        z, gx, gy, xx, xy, yy, rel = np.moveaxis(neighbour, -1, 0)
        # Neighbour is at (u+dx,v+dy). The queried ray points back by (-dx,-dy).
        p = z-gx*dx-gy*dy
        use = (p > 0.) & (np.abs(p-d) <= 1.5)
        rel = np.where(use, rel, 0.)
        if kernel == "equal":
            weight = rel
        else:
            ratio = np.divide(z, p, out=np.zeros_like(z), where=use)
            norm = xx*dx*dx+2*xy*dx*dy+yy*dy*dy if kernel != "round" else dx*dx+dy*dy
            r2 = np.where(use, norm*ratio**2, 0.)
            if kernel == "compact":
                weight = rel * np.maximum(0., 1.-.25*r2)**2
            else:
                weight = rel * np.exp(-.5*r2)
        numer += weight * np.where(use, p-d, 0.)
        denom += weight
    step = np.divide(numer, denom, out=np.zeros_like(d), where=denom > 0)
    bound = np.minimum(.6, d*.25)
    return d + np.clip(step, -bound, bound)


def reconstruct(left, right, left_ok, right_ok, *, minimum=64, count=304):
    """Build an indexed Gaussian field from two pairs of 12-bit images.

    Input arrays have shape (2, rows, columns), with matching lamp order.
    Use field.surface(camera) for metric cloud export, readout(field) for
    the separate neighbourhood depth estimate.
    """
    seq = [np.asarray(a) for a in (left, right, left_ok, right_ok)]
    if seq[0].ndim != 3 or seq[0].shape[0] != 2 or any(x.shape != seq[0].shape for x in seq):
        raise ValueError("expected four aligned (2, H, W) arrays")
    return fit(*(stereo(*items, minimum=minimum, count=count) for items in zip(*seq, strict=True)))
