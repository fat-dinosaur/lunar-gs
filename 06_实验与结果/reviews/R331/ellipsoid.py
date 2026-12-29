"""R331: labelled local pinhole footprints -> a 3D covariance or a family.

NumPy only. Row/column order on screen is (u,v), not array (v,u). Use metres,
pixels, world-to-camera rotations and world camera centres. Covariances are
in squared units. Every PSF is specified explicitly, including zero.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

_REL = 1e-10
_EPS = np.finfo(float).eps
_I2 = np.eye(2)
_BASIS = np.array([np.diag(row) for row in np.eye(3)] +
                  [(np.outer(a, b)+np.outer(b, a))/np.sqrt(2.)
                   for a, b in combinations(np.eye(3), 2)])


class Reject(ValueError):
    """Incompatible data, unusable geometry or failed numerical checks."""


def _finite(x):
    if np.iscomplexobj(x):
        raise Reject("complex data")
    a = np.asarray(x, dtype=float)
    if not np.isfinite(a).all():
        raise Reject("non-finite input or result")
    return a


def _need(test, reason):
    if not test:
        raise Reject(reason)


def _sym(a):
    return .5*(a+a.swapaxes(-2, -1))


def _block(x, n, d):
    x = _finite(x)
    if x.shape == (d, d):
        x = np.broadcast_to(x, (n, d, d))
    _need(x.shape == (n, d, d), "matrix shape")
    return x


def _cov(x, n, d, *, psd=False):
    a = _block(x, n, d)
    scale = np.max(abs(a), axis=(-2, -1))
    asym = np.max(abs(a-a.transpose(0, 2, 1)), axis=(-2, -1))
    _need(np.all(asym <= _REL*scale), "asymmetric covariance")
    a = _sym(a)
    low = np.linalg.eigvalsh(a)[:, 0]
    if psd:
        _need(np.all(low >= -64*_EPS*scale), "negative blur")
    else:
        _need(np.all(low > 0), "non-SPD covariance")
    return a


def _blur(psf, n):
    if psf is None or isinstance(psf, str):
        raise Reject("specify known PSF covariance, zero, or fit(..., psf='shared')")
    a = _finite(psf)
    if a.ndim == 0:
        a = a*_I2
    return _cov(a, n, 2, psd=True)


def _cameras(centres, rotations, K):
    c = _finite(centres)
    _need(c.ndim == 2 and c.shape[1] == 3 and len(c) >= 1, "camera centres")
    r, k = (_block(x, len(c), 3) for x in (rotations, K))
    _need(np.max(abs(r@r.transpose(0, 2, 1)-np.eye(3))) <= 1e-8 and
          np.min(np.linalg.det(r)) > 0, "world-to-camera rotation")
    _need(np.all(k[:, 2] == (0, 0, 1)) and np.all(k[:, 1, 0] == 0) and
          np.min(k[:, (0, 1), (0, 1)]) > 0, "upper triangular pinhole K")
    return c, r, k


def project(mean, centres, rotations, K):
    """Return centres (V,2), Jacobians (V,2,3) at a fixed 3D mean."""
    c, r, k = _cameras(centres, rotations, K)
    p = _finite(mean)
    _need(p.shape == (3,), "3D mean")
    a = k@r
    h = np.einsum("vij,vj->vi", a, p-c)
    _need(np.all(h[:, 2] > 0), "point not in front")
    xy = h[:, :2]/h[:, 2:]
    j = (a[:, :2]-xy[:, :, None]*a[:, 2:])/h[:, 2:, None]
    return _finite(xy), _finite(j)


def _unit(direction):
    v = _finite(direction)
    _need(v.shape == (3,) and np.linalg.norm(v) > 0, "nonzero direction")
    return v/np.linalg.norm(v)


def _pack(blocks):
    return np.stack((blocks[..., 0, 0], blocks[..., 1, 1],
                     np.sqrt(2.)*blocks[..., 0, 1]), axis=-1).reshape(-1)


def _design(j):
    return np.stack([_pack(_sym(j@e@j.transpose(0, 2, 1))) for e in _BASIS], axis=1)


def _push(j, s):
    return _sym(j@s@j.transpose(0, 2, 1))


def _axes(s):
    w, r = np.linalg.eigh(s)
    _need(w[0] > 64*_EPS*w[-1], "non-SPD or numerically singular solution")
    r = r[:, ::-1].copy()
    if np.linalg.det(r) < 0:
        r[:, -1] *= -1
    return np.sqrt(w[::-1]), r


def _family(j, fitted, rays, pair):
    i, k = pair
    e = _unit(np.cross(rays[i], rays[k]))
    t = [np.cross(e, rays[r]) for r in pair]
    blocks = []
    for r, v in zip(pair, t, strict=True):
        # W J = [e; v]. No normal equations.
        w = np.linalg.lstsq(j[r].T, np.stack((e, v), axis=1), rcond=None)[0].T
        blocks.append(_sym(w@fitted[r]@w.T))
    a = (blocks[0][0, 0]+blocks[1][0, 0])/2
    _need(a > 0, "common variance not positive")
    b, d = np.array([[m[1, 0], m[1, 1]] for m in blocks]).T
    v = d-b*b/a
    _need(np.min(v) > 0, "nonpositive conditional variance")
    half = np.sqrt(v[0])*np.sqrt(v[1])
    g = np.diag([0., *v])+np.outer([a, *b], [a, *b])/a
    h = np.zeros((3, 3))
    h[1, 2] = h[2, 1] = half
    inv = np.linalg.inv(np.stack((e, *t)))
    return _sym(inv@g@inv.T), _sym(inv@h@inv.T)


@dataclass(frozen=True)
class Recovery:
    """rank 5: covariance + rho*delta for -1<rho<1. rank 6: unique LS fit."""
    covariance: np.ndarray
    delta: np.ndarray
    rank: int
    singular_values: np.ndarray
    residual_px2: float
    psf_px2: np.ndarray
    shared_separation: float

    @property
    def condition_observed(self):
        """Condition number on identifiable coordinates, with blur fixed."""
        return float(self.singular_values[0]/self.singular_values[self.rank-1])

    def at(self, rho=0.):
        _need(np.isfinite(rho) and abs(rho) < 1 and (rho == 0 or self.rank == 5),
              "invalid rho or unique fit")
        s = _finite(self.covariance+rho*self.delta)
        _axes(s)
        return s

    def endpoints(self):
        """PSD limits, never valid training kernels. For rank 6 both equal the fit."""
        return self.covariance-self.delta, self.covariance+self.delta

    def sigma_bounds(self, direction):
        """Infimum and supremum of marginal standard deviation in metres."""
        n = _unit(direction)
        v = np.array([n@s@n for s in self.endpoints()])
        _need(v.min() >= -1e-10*np.linalg.norm(self.covariance), "endpoint instability")
        return tuple(np.sqrt(np.maximum(0., np.sort(v))))

    def match_prior(self, prior, *, rho_limit):
        """Nearest covariance in Frobenius norm on the caller's closed subsegment."""
        _need(0 <= rho_limit < 1, "rho_limit outside [0,1)")
        s = _cov(prior, 1, 3)[0]
        if self.rank == 6:
            return 0.
        t = np.sum((s-self.covariance)*self.delta)/np.sum(self.delta**2)
        return float(np.clip(t, -rho_limit, rho_limit))

    def lateral_prior(self, J, screen, *, psf, rho_limit):
        """A weak isotropic reference using only one eye's transverse scales."""
        j = _finite(J)
        _need(j.shape == (2, 3) and np.linalg.matrix_rank(j) == 2, "Jacobian rank")
        measured = _cov(screen, 1, 2)[0]-_blur(psf, 1)[0]
        _need(np.linalg.eigvalsh(measured)[0] > 0, "non-SPD deblurred reference")
        back = np.linalg.pinv(j)
        prior = np.trace(back@measured@back.T)/2*np.eye(3)
        return self.match_prior(prior, rho_limit=rho_limit)

    def extra_view(self, J, screen, *, psf, budget_px2):
        """Bounds for rho from one additional view. Intersect with (-1,1).

        The original fitted two-plane observations are held fixed. Return
        (lo, hi, gain_px2_per_rho). A singleton strictly inside is admissible.
        """
        _need(self.rank == 5 and np.isfinite(budget_px2) and budget_px2 >= 0, "gate input")
        j = _finite(J)
        _need(j.shape == (2, 3) and np.linalg.matrix_rank(j) == 2, "Jacobian rank")
        f = _cov(screen, 1, 2)[0]
        blur = _blur(psf, 1)[0]
        y = f-blur-j@self.covariance@j.T
        v = j@self.delta@j.T
        gain = np.linalg.norm(v)
        _need(gain > 512*_EPS*np.linalg.norm(j)**2*np.linalg.norm(self.delta),
              "extra view insensitive or numerically unresolved")
        t = float(np.sum(y*v)/gain**2)
        rem = np.linalg.norm(y-t*v)
        # A zero budget requests a point estimate up to arithmetic round-off.
        # Never turn a nearly singular endpoint into an admissible singleton.
        tol = 512*_EPS*(np.linalg.norm(f)+np.linalg.norm(blur)+np.linalg.norm(j)**2*
                        (np.linalg.norm(self.covariance)+np.linalg.norm(self.delta)))
        if budget_px2 == 0.:
            _need(rem <= tol, "incompatible extra view")
            _need(abs(t)+tol/gain < 1, "no numerically interior solution")
            self.at(t)
            return t, t, float(gain)
        _need(rem <= budget_px2+tol, "incompatible extra view")
        _need(rem <= budget_px2, "extra view on unresolved budget boundary")
        width = np.sqrt((budget_px2-rem)*(budget_px2+rem))/gain
        lo, hi = max(-1., t-width), min(1., t+width)
        _need(lo <= hi and lo < 1 and hi > -1, "no SPD kernel within budget")
        _need(lo < 1-tol/gain and hi > -1+tol/gain, "unresolved SPD boundary")
        return float(lo), float(hi), float(gain)


def fit(J, screen, *, psf, budget_px2=0., rcond=1e-11):
    """Frobenius least squares on stacked screen covariances, no SPD clipping.

    J (V,2,3); screen (V,2,2); psf is a shared scalar variance, a 2x2
    covariance, one per view, or 'shared' for unknown common scalar variance.
    budget_px2 is the allowed joint Frobenius residual, excluding round-off.
    """
    j = _finite(J)
    _need(j.ndim == 3 and j.shape[1:] == (2, 3) and len(j) >= 2, "need >=2 views")
    _need(np.isfinite(budget_px2) and budget_px2 >= 0 and 0 < rcond < 1, "budget or rcond")
    _need(np.shape(screen) == (len(j), 2, 2), "need one footprint per view")
    f = _cov(screen, len(j), 2)
    _, sv, vt = np.linalg.svd(j, full_matrices=True)
    _need(np.all(sv[:, 1] > sv[:, 0]*rcond), "singular Jacobian")
    rays = vt[:, -1]
    pair = max(combinations(range(len(j)), 2), key=lambda p: np.linalg.norm(np.cross(*rays[list(p)])))
    dist = np.linalg.norm(np.cross(rays[:, None], rays[None]), axis=2)
    _need(dist[pair] > 256*_EPS, "only one view direction")
    n = 6 if np.any(np.min(dist[:, list(pair)], axis=1) > 256*_EPS) else 5
    a = _design(j)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    _need(s[n-1] > s[0]*rcond, "poorly resolved operator")
    u = u[:, :n]
    lamp = _pack(np.broadcast_to(_I2, f.shape))
    free = lamp-u@(u.T@lamp)
    sep = np.linalg.norm(free)/np.linalg.norm(lamp)
    if isinstance(psf, str) and psf == "shared":
        _need(sep > max(rcond, 512*_EPS*s[0]/s[n-1]), "unidentifiable or unstable shared PSF")
        y = _pack(f)
        var = (free@(y-u@(u.T@y)))/(free@free)
        psf = max(0., var)  # nonnegative scalar LS optimum
    blur = _blur(psf, len(j))
    y = _pack(f-blur)
    x = vt[:n].T@((u.T@y)/s[:n])
    ls = np.tensordot(x, _BASIS, axes=1)
    if n == 5:
        centre, delta = _family(j, _push(j, ls), rays, pair)
    else:
        centre, delta = ls, np.zeros_like(ls)
    _finite(centre)
    _finite(delta)
    _axes(centre)
    if n == 6:
        scale = np.linalg.norm(f)+np.linalg.norm(blur)+s[0]*np.linalg.norm(ls)
        _need(np.linalg.eigvalsh(centre)[0] > 64*_EPS*scale/s[n-1],
              "unresolved smallest eigenvalue")
    tol = _REL*max(np.linalg.norm(f), np.linalg.norm(blur))
    err = float(np.linalg.norm(_push(j, centre)+blur-f))
    _need(err <= budget_px2+tol, "footprint residual exceeds budget")
    _need(np.linalg.norm(_push(j, delta)) <= tol, "unresolved null direction")
    return Recovery(centre, delta, n, s, err, blur, float(sep))


@dataclass(frozen=True)
class Seed:
    mean: np.ndarray
    fit: Recovery
    max_center_error_px: float
    ray_condition: float

    def parameters(self, rho=0.):
        """JSON-ready geometry. Rotation columns are world eigenvectors."""
        cov = self.fit.at(rho)
        scales, rotation = _axes(cov)
        return dict(mean_m=self.mean.tolist(), sigma_m=scales.tolist(),
                    rotation=rotation.tolist(), covariance_m2=cov.tolist(), rho=float(rho))


def initialize(screen_centres, screen, centres, rotations, K, *, psf,
               max_center_px=0., budget_px2=0., rcond=1e-11):
    """Triangulate using shortest distances to lines, then invert footprints."""
    c, r, k = _cameras(centres, rotations, K)
    xy = _finite(screen_centres)
    _need(len(c) >= 2 and xy.shape == (len(c), 2), "one centre per camera")
    _need(0 < rcond < 1 and np.isfinite(max_center_px) and max_center_px >= 0,
          "centre budget or rcond")
    pix = np.column_stack((xy, np.ones(len(xy))))
    rays = (r.transpose(0, 2, 1)@np.linalg.solve(k, pix[:, :, None]))[:, :, 0]
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    a = np.eye(3)-rays[:, :, None]*rays[:, None, :]
    rhs = np.einsum("vij,vj->vi", a, c-c[0])
    x, _, rank, s = np.linalg.lstsq(a.reshape(-1, 3), rhs.ravel(), rcond=rcond)
    _need(rank == 3, "unresolved centre")
    mean = x+c[0]
    projected, j = project(mean, c, r, k)
    err = float(np.linalg.norm(projected-xy, axis=1).max())
    _need(err <= max_center_px+_REL*max(1., abs(xy).max()), "centre residual exceeds budget")
    rec = fit(j, screen, psf=psf, budget_px2=budget_px2, rcond=rcond)
    return Seed(mean, rec, err, float(s[0]/s[-1]))
