"""R388. Inverse of an isolated perspective ray maximum, CPU only.

Coordinates are pixels, the left camera centre is the origin, right camera at
(B,0,0) in metres. All widths are Gaussian standard deviations.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import field
else:
    import field


@dataclass(frozen=True)
class Camera:
    f: float = 800.
    baseline: float = 1.

    def matrix(self, xyz):
        """Jacobian to left x, right x, shared y, principal point at zero."""
        x, y, z = xyz
        if min(self.f, self.baseline, z) <= 0:
            raise ValueError("camera or cheirality")
        return self.f/z*np.array([[1., 0., -x/z], [1., 0., (self.baseline-x)/z],
                                  [0., 1., -y/z]])

    def center(self, peak):
        u, v, d = peak
        if d <= 0:
            raise ValueError("stereo peak order")
        return np.array([u, v, self.f])*self.baseline/d

    def lift(self, peak, c):
        xyz = self.center(peak)
        inverse = np.linalg.solve(self.matrix(xyz), np.eye(3))
        return xyz, inverse @ c @ inverse.T


def cov3(sl, sr, sv, kl, kr, rho):
    """Covariance of (left x, right x, shared y) in the tangent frame."""
    if min(sl, sr, sv) <= 0 or abs(rho) >= 1:
        raise ValueError("non-SPD")
    return np.array([[sl**2, rho*sl*sr, 0.], [rho*sl*sr, sr**2, 0.], [0., 0., 0.]]) + (
        sv**2*np.outer([kl, kr, 1.], [kl, kr, 1.]))


def project(c):
    sv = np.sqrt(c[2, 2])
    k = c[:2, 2]/sv**2
    a = c[:2, :2]-np.outer(k, k)*sv**2
    widths = np.sqrt(np.diag(a))
    return np.array([*widths, sv, *k, a[0, 1]/widths.prod()])


def ray_value(cam, xyz, cov, pixel, eye):
    """Independent physical-space projection, not using the inverse formula."""
    o = np.zeros_like(pixel, dtype=float)
    o[..., 0] = np.asarray(eye)*cam.baseline
    delta = np.concatenate((xyz[:2]-o, np.full_like(o[..., :1], xyz[2])), axis=-1)
    direction = np.concatenate((pixel/cam.f, np.ones_like(o[..., :1])), axis=-1)
    inv = np.linalg.inv(cov)
    weighted = direction @ inv
    t = np.maximum(0., (weighted*delta).sum(-1)/(weighted*direction).sum(-1))
    gap = delta-direction*t[..., None]
    return np.exp(-.5*((gap @ inv)*gap).sum(-1))


def axes(cov):
    val, rot = np.linalg.eigh((cov+cov.T)/2)
    rot = rot[:, ::-1].copy()
    if val[0] <= 0:
        raise ValueError("non-SPD")
    rot[:, -1] *= np.sign(np.linalg.det(rot))
    return np.sqrt(val[::-1]), rot


def one_state(xyz, cov, opacity=.9, gray=.75):
    s, r = axes(cov)
    q = Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]]
    out = dict(xyz=np.array([xyz]), scale=s[None], quat=q[None],
               alpha=np.array([opacity]), gray=np.array([gray]),
               id=np.array([17], np.int64), born=np.array([0], np.int64),
               parent=np.array([-1], np.int64))
    field.validate(out)
    return out


DIRECTIONS = np.array([[1., 0.], [0., 1.], [1., 1.]])
PROBES = DIRECTIONS[:, None, None, :]*np.array([1., 2.])[None, :, None, None]*np.array(
    [1., -1.])[None, None, :, None]


def pairs(values):
    """Return a marginal, the odd coefficient, three directional eta estimates.

    Do not require positive recovered eta for an independently usable odd term.
    """
    if (values.shape != (3, 2, 2) or not np.isfinite(values).all()
            or values.min() <= 0 or values.max() >= 1):
        raise ValueError("normalization")
    rec = -.5 / np.log(values)
    mean = rec.mean(axis=-1)
    half = (rec[:, :, 0]-rec[:, :, 1])/2
    slope = (mean[:, 0]-mean[:, 1])/.75
    if min(slope) <= 0:
        raise ValueError("radii inconsistent")
    odd = (half*[1., 2.]).mean(axis=1)/(2*slope)
    eta = mean[:, 0]-slope-slope*odd**2
    xx, yy, diag = 1/slope
    cross = (diag-xx-yy)*.5
    hess = np.array([[xx, cross], [cross, yy]])
    np.linalg.cholesky(hess)
    return np.linalg.inv(hess), odd[:2], eta


def stereo_pairs(obs, disparity):
    left, right = [pairs(x) for x in obs]
    a, b = [np.linalg.det(c)/c[1, 1] for c, _, _ in (left, right)]
    g = .5*(a*(1-disparity*left[1][0])+b*(1+disparity*right[1][0]))
    sv = np.sqrt(.5*(left[0][1, 1]+right[0][1, 1]))
    kl, kr = [c[0, 1]/c[1, 1] for c, _, _ in (left, right)]
    return np.array([np.sqrt(a), np.sqrt(b), sv, kl, kr, g/np.sqrt(a*b)])
