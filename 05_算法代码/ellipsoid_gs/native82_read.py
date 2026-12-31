"""CPU diagnostic of an exported native 3-D field. No GPU or per-pixel depth-map shortcuts."""
import numpy as np

if __package__:
    from . import field
    from .native82_field import need
else:
    import field
    from native82_field import need


def conics(k, state, eye, variance):
    """Project physical semiaxes at each actual center. Extra PSF is isotropic pixel variance."""
    need(eye in (0, 1) and np.isfinite(variance) and variance >= 0, "eye, PSF")
    xyz = state["xyz"]
    x, y, z = xyz.T
    axes = field.matrices(state["quat"])*state["scale"][:, None, :]
    ax, ay, az = axes.transpose(1, 0, 2)
    du = (k.fx/z)[:, None]*(ax-((x-eye*k.base)/z)[:, None]*az)
    dv = (k.fy/z)[:, None]*(ay-(y/z)[:, None]*az)
    uu = (du*du).sum(1)+variance
    vv = (dv*dv).sum(1)+variance
    uv = (du*dv).sum(1)
    det = uu*vv-uv**2
    need(np.isfinite(det).all() and np.all(det > 0.), "projected SPD")
    return k.project(xyz, eye), (vv/det, -uv/det, uu/det), np.sqrt(np.stack((uu, vv)))


def composite(p, index, a, state):
    """No concatenation of pixel and kernel into a base-N address."""
    need(p.dtype == index.dtype == np.int64 and (a > 0).all() and (a < 1).all(), "keys")
    order = np.lexsort((state["id"][index], state["xyz"][index, 2], p))
    p, index, a = p[order], index[order], a[order]
    start = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
    prefix = np.r_[0., np.cumsum(np.log1p(-a), dtype=np.float64)]
    before = prefix[:-1]-np.repeat(prefix[start], np.diff(np.r_[start, len(p)]))
    w = a*np.exp(before)
    mass = np.add.reduceat(w, start)
    need(np.isfinite(mass).all() and mass.max() < 1.+1e-8, "opacity")
    gray = np.add.reduceat(w*state["gray"][index], start)
    z = np.add.reduceat(w*state["xyz"][index, 2], start)/mass
    return p[start], gray, mass.clip(0., 1.), z, p, index, w


def render(k, state, eye, use, variance=.30, step=16):
    """Read full bands. The loss domain affects kernel mass only. Zero denotes absent Z."""
    H, W = k.height, k.width
    need(use.shape == (H, W) and use.dtype == bool and step > 0, "domain")
    need(H*W < 2**62, "address range")
    uv, (a, b, c), sigma = conics(k, state, eye, variance)
    u, v = uv.T
    x0, y0 = np.floor(uv+.5).astype(np.int64).T
    rx, ry = np.ceil(3.*sigma.max(1)).astype(np.int64)
    need(max(rx, ry) <= 8, "unregistered radius")
    image, alpha, z = np.zeros((3, H*W))
    mass = np.zeros(len(u))
    count = 0
    for top in range(0, H, step):
        bot = min(top+step, H)
        ids = np.flatnonzero((y0+ry >= top) & (y0-ry < bot)).astype(np.int64)
        if not ids.size:
            continue
        pixels, kernels, opacity = [], [], []
        for j in range(-ry, ry+1):
            y = y0[ids]+j
            valid = (y >= top) & (y < bot)
            if not valid.any():
                continue
            i, y = ids[valid], y[valid]
            dy = y-v[i]
            A, B, C = a[i], 2.*b[i]*dy, c[i]*dy**2
            for s in range(-rx, rx+1):
                x = x0[i]+s
                dx = x-u[i]
                q = A*dx**2+B*dx+C
                hit = (q <= 9.) & (x >= 0) & (x < W)
                if not hit.any():
                    continue
                pixels.append(y[hit]*np.int64(W)+x[hit])
                kernels.append(i[hit])
                opacity.append(state["alpha"][i[hit]]*np.exp(-.5*q[hit]))
        if not pixels:
            continue
        p, f, t, zz, pp, jj, w = composite(
            np.concatenate(pixels), np.concatenate(kernels), np.concatenate(opacity), state)
        image[p], alpha[p], z[p] = f, t, np.where(t > 1.e-6, zz, 0.)
        mass += np.bincount(jj, weights=w*use.ravel()[pp], minlength=len(u))
        count += len(pp)
    need(np.all((image >= 0.) & (image <= alpha+1e-8)), "radiance")
    need(abs(mass.sum()-alpha[use.ravel()].sum()) <= 1e-4, "budget")
    return dict(image=image.reshape(H, W), alpha=alpha.reshape(H, W),
                z=z.reshape(H, W), mass=mass), dict(contributions=count,
                nonzero_mass=int((mass > 0).sum()), total_mass=float(mass.sum()),
                max_loop_radius=[int(rx), int(ry)])
