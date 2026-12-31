"""R401: native stereo to a positive 3-axis state. No source or measurement I/O."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation

if __package__:
    from . import field
else:
    import field


def need(condition, why):
    if not condition:
        raise ValueError(why)


@dataclass(frozen=True)
class Input:
    camera: object
    core: tuple
    gray: np.ndarray
    old: np.ndarray
    lo: int
    hi: int

    @property
    def cut(self):
        x, y, r, b = self.core
        return np.s_[y:b, x:r]

    def check(self):
        k = self.camera
        x, y, r, b = self.core
        need(self.gray.shape == (2, k.height, k.width) and self.gray.dtype == np.uint8, "gray8")
        need(0 <= x < r <= k.width and 0 <= y < b <= k.height, "left crop")
        need(self.old.shape == (b-y, r-x) and self.old.dtype == np.float64
             and not np.isinf(self.old).any(), "old grid")
        need(k.width*k.height < 2**62 and self.lo < self.hi and self.lo+k.offset > 0., "bounds")
        need(x-self.hi >= 0 and r-self.lo <= k.width, "right crop")
        need(np.isfinite(self.old).any(), "this trial requires some anchors")
        self.legal(self.old)

    def legal(self, d):
        k = self.camera
        x0, y0 = self.core[:2]
        need(d.shape == self.old.shape and not np.isinf(d).any(), "direct shape")
        y, x = np.nonzero(np.isfinite(d))
        z = k.fx*k.base / d[y, x]
        ur = x+x0+k.offset-d[y, x]
        need(np.all((z > .21) & (z < 120.) & (ur >= 0.) & (ur <= k.width-1)), "nonphysical rays")
        need(np.all(np.abs(ur-k.right_cx) <= .65*k.width)
             and np.all(np.abs(x+x0-k.cx) <= .65*k.width)
             and np.all(np.abs(y+y0-k.cy) <= .65*k.height), "guard")

    def masks(self):
        """R387 domains. Right prior is a projection of the old LEFT hypotheses."""
        x, y, r, b = self.core
        loss = np.zeros_like(self.gray, dtype=bool)
        loss[0, y:b, x:r] = True
        loss[1, y:b, x-self.hi:r-int(np.floor(-self.camera.offset+1.))] = True
        prior = np.zeros_like(loss)
        ok = np.isfinite(self.old)
        prior[0, y:b, x:r] = ok
        yy, xx = np.nonzero(ok)
        col = np.floor(xx+x+self.camera.offset-self.old[ok]+.5).astype(np.int64)
        prior[1, y+yy, col] = True
        need(not np.any(prior & ~loss), "prior outside mask")
        return loss, prior


def gradient(d):
    """Restricted centered differences on one modal surface, no toroidal boundary."""
    out = np.zeros((*d.shape, 2), np.float64)
    for dst, a in ((out[:, :, 0], d), (out[:, :, 1].T, d.T)):
        s, u, t = a[:, :-2], a[:, 1:-1], a[:, 2:]
        keep = (abs(s-u) <= 2.) & (abs(t-u) <= 2.)
        dst[:, 1:-1] = np.where(keep, np.clip((t-s)*.5, -.65, .65), 0.)
    return out


def row_linear(old):
    """R398 row interpolation and one-sided extrapolation; nearest only for empty rows."""
    measured = np.isfinite(old)
    need(measured.any(), "no source")
    near = nd.distance_transform_edt(~measured, return_distances=False, return_indices=True)
    value = old[tuple(near)]
    x = np.arange(old.shape[1], dtype=np.int64)
    fallback = 0
    outside = 0
    for y in range(len(old)):
        at = x[measured[y]]
        if at.size:
            value[y] = np.interp(x, at, old[y, at])
            outside += int(at[0] + len(x)-1-at[-1])
        else:
            fallback += len(x)
    return value, dict(empty_row=fallback, one_side=outside, two_sides=int((~measured).sum())-fallback-outside)


def pack(data, values, source=None, slope=None, width=None, pin=False):
    """Array contract: -2 unchanged O, -1 missing H, 0..7 nominated, 8 fallback, 9 direct."""
    known = np.isfinite(data.old)
    d = np.where(known, data.old, values).astype(np.float64)
    valid = np.isfinite(d)
    data.legal(d)
    g = gradient(d) if slope is None else slope.copy()
    g[known | ~valid] = 0.
    t = np.full_like(d, .20) if width is None else width.copy()
    t[known | ~valid] = .08
    size = np.full_like(g, .285)
    if not pin:
        dist = nd.distance_transform_edt(~known)
        limit = np.sqrt(np.maximum(.285**2, (dist/3.05)**2-.125**2))
        size = np.minimum(np.maximum(.285, .62/(1+1.5*np.abs(g))), limit[..., None])
        size[known | ~valid] = .285
    source = np.full(d.shape, 9, dtype=np.int64) if source is None else source.copy()
    source[known], source[~valid] = -2, -1
    return dict(D=d, z=data.camera.fx*data.camera.base/d, slope=g, tau=t,
                sx=size[..., 0].copy(), sy=size[..., 1].copy(), source=source)


def lift(data, params):
    """Factor conditional pixel covariance and pull it back to camera space, in blocks."""
    k, d = data.camera, params["D"]
    ids = np.flatnonzero(np.isfinite(d)).astype(np.int64)
    need(len(ids) > 0, "empty field")
    row, col = np.divmod(ids, np.int64(d.shape[1]))
    u = col+data.core[0]
    v = row+data.core[1]
    D = d.ravel()[ids]
    xyz = k.eye(0).inverse(np.column_stack((u, v)), D)
    shape = np.empty_like(xyz)
    quat = np.empty((len(ids), 4), dtype=np.float64)
    for start in range(0, len(ids), 8192):
        sl = slice(start, start+8192)
        slot = ids[sl]
        z = xyz[sl, 2]
        inverse = np.zeros((len(slot), 3, 3), dtype=np.float64)
        inverse[:, 0, 0], inverse[:, 1, 1] = z/k.fx, z/k.fy
        inverse[:, :, 2] = -xyz[sl]/D[sl, None]
        sx, sy, tau = (params[name].ravel()[slot] for name in ("sx", "sy", "tau"))
        g = params["slope"].reshape(-1, 2)[slot]
        F = np.zeros_like(inverse)
        F[:, 0, 0], F[:, 1, 1], F[:, 2, 2] = sx, sy, tau
        F[:, 2, 0], F[:, 2, 1] = g[:, 0]*sx, g[:, 1]*sy
        axes, shape[sl], _ = np.linalg.svd(inverse @ F)
        axes[:, :, 2] *= np.sign(np.linalg.det(axes))[:, None]
        quat[sl] = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
    state = dict(xyz=xyz, scale=shape, quat=quat, gray=(data.gray[0, v, u].astype(float)+.5)/256,
                 alpha=np.full(len(ids), .96), id=ids, parent=np.full_like(ids, -1),
                 born=(~np.isfinite(data.old.ravel()[ids])).astype(np.int64))
    field.validate(state)
    k.inspect(state)
    return state
