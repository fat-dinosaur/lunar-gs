"""First-order projection of a left-pixel tangent Gaussian in rectified stereo."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

_Array = NDArray[np.float64]


@dataclass(frozen=True)
class StereoTangent:
    """Leading dimensions index samples. All Jacobians map column vectors."""

    xyz: _Array                 # (..., 3), left camera frame [m]
    tangents: _Array            # (..., 3, 2), dXYZ/d(u, v) [m/px]
    cov3: _Array                # (..., 3, 3), rank two [m²]
    uv_right: _Array            # (..., 2), [px]
    jac_left: _Array            # (..., 2, 3), d(uv_left)/dXYZ [px/m]
    jac_right: _Array           # (..., 2, 3), d(uv_right)/dXYZ [px/m]
    disparity_gradient: _Array  # (..., 2), d(u_left-u_right)/d(u, v)
    warp: _Array                # (..., 2, 2), d(uv_right)/d(uv_left)
    cov_left: _Array            # (..., 2, 2), geometry only [px²]
    cov_right: _Array           # (..., 2, 2), geometry only [px²]
    obs_left: _Array            # (..., 2, 2), geometry + left sensor PSF [px²]
    obs_right: _Array           # (..., 2, 2), geometry + right sensor PSF [px²]


def _finite(value: ArrayLike, name: str) -> _Array:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _blur(geom: _Array, psf: ArrayLike | None) -> _Array:
    if psf is None:
        return geom.copy()
    cov = _finite(psf, "PSF covariance")
    if cov.shape[-2:] != (2, 2) or not np.array_equal(cov, cov.swapaxes(-1, -2)):
        raise ValueError("PSF covariance must be symmetric with shape (..., 2, 2)")
    # A rank-one kernel can acquire a tiny negative eigenvalue numerically.
    # Test |cov_xy| <= sqrt(var_x) sqrt(var_y), allowing roundoff at equality.
    xx, yy = cov[..., 0, 0], cov[..., 1, 1]
    if np.any(xx < 0) or np.any(yy < 0):
        raise ValueError("PSF variances must be nonnegative")
    bound = np.sqrt(xx) * np.sqrt(yy)
    if np.any(np.abs(cov[..., 0, 1]) - bound > 4 * np.finfo(float).eps * bound):
        raise ValueError("PSF covariance must be positive semidefinite")
    return geom + np.broadcast_to(cov, geom.shape)


def stereo_tangent(
    uv: ArrayLike,
    depth: ArrayLike,
    depth_gradient: ArrayLike,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    baseline: float,
    sigma_px: float,
    left_psf_cov: ArrayLike | None = None,
    right_psf_cov: ArrayLike | None = None,
) -> StereoTangent:
    """Lift one or more depth samples and project the local tangent Gaussian.

    The parallel pinholes have identical intrinsics (px). Coordinates point
    right, down, forward. The right camera center is (baseline, 0, 0) in m.
    Supply uv (..., 2) in (column, row) order, positive axial depth (...) in m,
    and depth_gradient (..., 2) in m/px, ordered (dz/du, dz/dv). The leading
    dimensions broadcast. Derivatives may be estimates on a single surface.
    sigma_px is the geometric standard deviation on the left image grid.
    Optional symmetric PSD sensor covariances (..., 2, 2) in px² broadcast
    to the sample grid and are added separately after geometric projection.

    No occlusion, clipping, inverse or regularization is applied. Check the
    signed warp determinant before use. A singular right footprint is possible.
    """
    camera = _finite([fx, fy, cx, cy, baseline, sigma_px], "camera and width")
    if camera.shape != (6,):
        raise ValueError("camera parameters and sigma_px must be scalars")
    fx, fy, cx, cy, baseline, sigma_px = camera
    if fx <= 0 or fy <= 0 or baseline < 0 or sigma_px <= 0:
        raise ValueError("require positive focal lengths and sigma_px, nonnegative baseline")

    uv = _finite(uv, "uv")
    z = _finite(depth, "depth")
    grad = _finite(depth_gradient, "depth_gradient")
    if uv.shape[-1:] != (2,) or grad.shape[-1:] != (2,):
        raise ValueError("uv and depth_gradient must have shape (..., 2)")
    if np.any(z <= 0):
        raise ValueError("depth must be positive")
    shape = np.broadcast_shapes(uv.shape[:-1], z.shape, grad.shape[:-1])
    uv = np.broadcast_to(uv, shape + (2,))
    z = np.broadcast_to(z, shape)
    grad = np.broadcast_to(grad, shape + (2,))

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        ray = np.ones(shape + (3,))
        ray[..., :2] = (uv - (cx, cy)) / (fx, fy)
        xyz = z[..., None] * ray
        # Product rule for XYZ = z * ray. Keep the pixel scale of each column.
        tangents = ray[..., :, None] * grad[..., None, :]
        tangents[..., 0, 0] += z / fx
        tangents[..., 1, 1] += z / fy
        cov3 = sigma_px**2 * (tangents @ tangents.swapaxes(-1, -2))

        disparity = fx * (baseline / z)
        uv_right = uv.copy()
        uv_right[..., 0] -= disparity
        jac_left = np.zeros(shape + (2, 3))
        jac_left[..., 0, 0] = fx / z
        jac_left[..., 1, 1] = fy / z
        jac_left[..., :, 2] = ((cx, cy) - uv) / z[..., None]
        jac_right = jac_left.copy()
        jac_right[..., 0, 2] += disparity / z

        # Closed forms avoid cancellation of the depth terms in J @ tangents.
        disparity_gradient = -(disparity / z)[..., None] * grad
        identity = np.broadcast_to(np.eye(2), shape + (2, 2))
        cov_left = sigma_px**2 * identity
        warp = identity.copy()
        warp[..., 0, :] -= disparity_gradient
        cov_right = sigma_px**2 * (warp @ warp.swapaxes(-1, -2))
        return StereoTangent(
            xyz=xyz, tangents=tangents, cov3=cov3, uv_right=uv_right,
            jac_left=jac_left, jac_right=jac_right,
            disparity_gradient=disparity_gradient, warp=warp,
            cov_left=cov_left, cov_right=cov_right,
            obs_left=_blur(cov_left, left_psf_cov),
            obs_right=_blur(cov_right, right_psf_cov),
        )
