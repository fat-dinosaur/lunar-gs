"""Rectified POLAR camera geometry. Points are rows. Pixel centers are integers."""
import numpy as np


def camera_from_a(poses, station, side, lamp, baseline_m):
    """T for X_camera = R X_A_left + t (meters), using a frozen E042 pose entry."""
    if station not in ('A', 'B', 'C') or side not in ('L', 'R'):
        raise ValueError('Unknown camera')
    if lamp not in ('30', '270', 'pooled') or not np.isfinite(baseline_m) or baseline_m <= 0:
        raise ValueError('Invalid calibration or pose selection')
    mat = np.eye(4)
    if station != 'A':
        mat = np.array(poses[station][lamp]['transform'], dtype=float, copy=True)
        if (mat.shape != (4, 4) or not np.isfinite(mat).all()
                or not np.allclose(mat[3], [0, 0, 0, 1])
                or not np.allclose(mat[:3, :3].T @ mat[:3, :3], np.eye(3))
                or not np.isclose(np.linalg.det(mat[:3, :3]), 1)):
            raise ValueError('Invalid E042 pose')
    if side == 'R':
        mat[0, 3] -= baseline_m
    return mat


def relative(src_from_a, dst_from_a):
    """Map source camera coordinates to destination camera coordinates."""
    return dst_from_a @ np.linalg.inv(src_from_a)


def pixels_h(uv):
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    return np.column_stack((uv, np.ones(len(uv))))


def unproject(uv, z_m, k):
    """Use optical-axis depth, not the range along a unit ray."""
    return (pixels_h(uv) @ np.linalg.inv(k).T) * np.asarray(z_m).reshape(-1, 1)


def project(xyz_m, dst_from_src, k):
    """Return destination uv (NaN behind camera), signed z in meters. No raster clipping."""
    xyz = np.asarray(xyz_m).reshape(-1, 3) @ dst_from_src[:3, :3].T + dst_from_src[:3, 3]
    proj = xyz @ np.asarray(k).T
    uv = np.full((len(xyz), 2), np.nan)
    good = np.isfinite(proj).all(axis=1) & (xyz[:, 2] > 0)
    uv[good] = proj[good, :2] / proj[good, 2:]
    return uv, xyz[:, 2]


def epipolar_px(src_uv, dst_uv, dst_from_src, k):
    """Maximum of the two point-line distances. Shared rectified K. Undefined = inf."""
    x, y, z = dst_from_src[:3, 3]
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    inv = np.linalg.inv(k)
    f = inv.T @ cross @ dst_from_src[:3, :3] @ inv
    a, b = pixels_h(src_uv), pixels_h(dst_uv)
    lb, la = a @ f.T, b @ f
    num = np.abs((lb * b).sum(axis=1))
    denom = np.minimum(np.linalg.norm(la[:, :2], axis=1), np.linalg.norm(lb[:, :2], axis=1))
    return np.divide(num, denom, out=np.full_like(num, np.inf), where=denom > 0)
