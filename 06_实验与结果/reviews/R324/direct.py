"""R324. Unvectorized pinhole / rank-two calculation. No production imports."""

from dataclasses import dataclass
from math import exp

import numpy as np


@dataclass(frozen=True)
class Camera:
    fx: float = 367.0
    fy: float = 291.0
    cx: float = 3.75
    cy: float = 6.25
    baseline: float = 0.17

    def ray(self, u, v):
        return np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])

    @property
    def k(self):
        return self.fx * self.baseline


def direct(cam, origin, target, d, slope, moment):
    """Trace one ray. The supplied disparity is effective, after bias removal."""
    if d <= 0 or cam.k <= 0:
        raise ValueError("expected positive source disparity and scale")
    center = (cam.k / d) * cam.ray(*origin)
    dr = np.diag([1.0 / cam.fx, 1.0 / cam.fy, 0.0])[:, :2]
    tangent = (cam.k * dr - np.outer(center, slope)) / d
    normal = np.cross(tangent[:, 0], tangent[:, 1])
    normal /= np.linalg.norm(normal)
    cov3 = tangent @ moment @ tangent.T
    eig, axes = np.linalg.eigh(cov3)
    if not (abs(eig[0]) < eig[2] * 1e-12 < eig[1]):
        raise ValueError("unexpected numerical rank")
    direction = cam.ray(*target)
    incidence = normal @ direction
    if incidence == 0:
        raise ValueError("parallel ray")
    z = normal @ center / incidence
    if not np.isfinite(z) or z <= 0:
        raise ValueError("no forward intersection")
    step = z * direction - center
    coeff = axes.T @ step
    normal_error = max(abs(coeff[0]), abs(normal @ step))
    if normal_error > 1e-9:
        raise ValueError("off the support plane")
    q = np.sum(coeff[1:] ** 2 / eig[1:])
    return np.array([cam.k / z, q, exp(-0.5 * q), normal_error])


def projection(origin, target, d, slope, moment):
    delta = np.subtract(target, origin)
    ds = d + np.dot(slope, delta)
    if ds <= 0:
        raise ValueError("no forward intersection")
    q = (d / ds) ** 2 * (delta @ np.linalg.solve(moment, delta))
    return np.array([ds, q, exp(-0.5 * q)])


def fixtures():
    """Pair of disparity fields in px, NaN for holes. No external inputs."""
    y, x = np.mgrid[-5:6, -6:7]
    plane = 10.0 + (3 * x - 2 * y) / 16
    yield "plane", plane, plane
    curve = 8.0 + (5 * x * x + 3 * y * y - 4 * x * y) / 16
    yield "curved", curve, curve + (x + y) % 2 / 4
    a, b = plane.copy(), plane.copy()
    a[x >= 1] += 7.0
    b[x >= 0] += 7.0
    a[(x + 3 * y) % 5 == 1] = np.nan
    b[(2 * x + y) % 5 == 0] = np.nan
    a[2, 2] = b[2, 2] = 22.0
    a[7:9, 7:10] = b[7:9, 7:10] = np.nan
    yield "step_holes", a, b


def probe():
    moment = np.array([[1.1, -0.4], [-0.4, 0.65]])
    slope = [0.33, -0.21]
    point, target, d = (4, 6), (5, 5), 6.25
    hit = direct(Camera(), point, target, d, slope, moment)
    assert np.max(abs(hit[:3] - projection(point, target, d, slope, moment))) < 1e-8
    return hit


if __name__ == "__main__":
    print(probe())
