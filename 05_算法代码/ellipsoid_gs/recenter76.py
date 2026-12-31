"""R370. Full camera-frame Gaussian relocation from rectified stereo, CPU only.

All camera distances and scales are in m. Image coordinates are pixel centres.
d=u_left-u_right in px, u increasing right, v down. No file or evaluation inputs.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .field import KEYS, matrices, validate
else:
    from field import KEYS, matrices, validate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _jac(rig, x):
    z = x[:, 2]
    f = np.array([rig.fx, rig.fy])
    j = np.zeros((len(x), 3, 3))
    j[:, 0, 0] = rig.fx/z
    j[:, 1, 1] = rig.fy/z
    j[:, :2, 2] = -(x[:, :2]/z[:, None])*f/z[:, None]
    j[:, 2, 2] = -(rig.fx*rig.base/z)/z
    return j


def project(rig, state):
    """Return centres (u,v,d) and unfiltered joint tangent covariance, in px and px²."""
    validate(state)
    x = state['xyz'].astype(float)
    q = np.column_stack((rig.project(x), rig.fx*rig.base/x[:, 2]))
    axes = matrices(state['quat'].astype(float))*state['scale'][:, None, :]
    linear = _jac(rig, x) @ axes
    cov = linear @ linear.swapaxes(1, 2)
    require(np.isfinite(q).all() and np.isfinite(cov).all(), 'nonfinite projection')
    return q, cov


def transport(rig, state, delta_px):
    """Pure operation. Preserve the full (u,v,d) covariance, translating only d."""
    n = validate(state)
    step = np.asarray(delta_px, float)
    require(step.shape == (n,) and np.isfinite(step).all(), 'delta')
    out = {k: state[k].copy() for k in KEYS}
    mask = step != 0
    if not mask.any():
        return out
    x = state['xyz'][mask].astype(float)
    d = rig.fx*rig.base/x[:, 2] + step[mask]
    require((d > 0).all() and np.isfinite(d).all(), 'invalid target disparity')
    moved = rig.inverse(rig.project(x), d)
    old = matrices(state['quat'][mask].astype(float))*state['scale'][mask, None, :]
    screen = _jac(rig, x) @ old
    try:
        basis = np.linalg.solve(_jac(rig, moved), screen)
        u, axes, _ = np.linalg.svd(basis)
    except np.linalg.LinAlgError as exc:
        raise ValueError('singular transport') from exc
    require(np.isfinite(axes).all() and (axes[:, 2] > 1.e-8*axes[:, 0]).all(),
            'numerically singular axes')
    u[:, :, 2] *= np.sign(np.linalg.det(u))[:, None]
    quat = Rotation.from_matrix(u).as_quat()[:, [3, 0, 1, 2]]
    for k, value in [('xyz', moved), ('scale', axes), ('quat', quat)]:
        out[k] = out[k].astype(float)
        out[k][mask] = value
    validate(out)
    _, actual = project(rig, out)
    expect = screen @ screen.swapaxes(1, 2)
    norm = lambda a: np.linalg.norm(a, axis=(1, 2))
    require((norm(actual[mask]-expect) <= 1.e-8*norm(expect)).all(), 'projection drift')
    return out


_TO_RIGHT = np.array([[1., 0., -1.], [0., 1., 0.]])


def views(rig, state):
    """Centre-sorted CPU splats, black background. This is not the CUDA renderer."""
    q, cov = project(rig, state)
    results = []
    for eye in (0, 1):
        uv = q[:, :2] if not eye else q @ _TO_RIGHT.T
        screen = cov[:, :2, :2] if not eye else _TO_RIGHT @ cov @ _TO_RIGHT.T
        screen = screen+.3*np.eye(2)
        conic = np.linalg.inv(screen)
        h, w = rig.height, rig.width
        trans = np.ones((h, w))
        color = np.zeros((h, w))
        az = np.zeros((h, w))
        share = np.zeros(len(q))
        z = state['xyz'][:, 2]
        for i in np.lexsort((state['id'], z)):
            a = state['alpha'][i]
            if a < 1/255:
                continue
            cx, cy = uv[i]
            rx, ry = np.sqrt(np.diag(screen[i])*2*np.log(255*a))
            x0, x1 = max(0, int(np.ceil(cx-rx))), min(w, int(np.floor(cx+rx))+1)
            y0, y1 = max(0, int(np.ceil(cy-ry))), min(h, int(np.floor(cy+ry))+1)
            if x0>=x1 or y0>=y1:
                continue
            dx, dy = np.arange(x0,x1)-cx, np.arange(y0,y1)[:,None]-cy
            m = conic[i]
            al = np.minimum(.99, a*np.exp(-.5*(dx*dx*m[0,0]+2*dx*dy*m[0,1]+dy*dy*m[1,1])))
            al[al<1/255] = 0.
            footprint = al.sum()
            if footprint == 0:
                continue
            sl = np.s_[y0:y1,x0:x1]
            t = trans[sl]
            contribution = t*al
            color[sl] += contribution*state['gray'][i]
            az[sl] += contribution*z[i]
            share[i] = contribution.sum()/footprint
            t *= 1-al
        alpha = 1-trans
        depth = np.divide(az, alpha, out=np.zeros_like(alpha), where=alpha>1.e-6)
        results.append(dict(image=color, alpha=alpha, z=depth, visibility=share))
    return tuple(results)
