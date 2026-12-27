"""Normalized surface patches. Coefficients ordered (height, albedo) x (value, x, y)."""
import numpy as np


def _stencil(xy, radius, mass):
    # Linear map taking sampled gradients to local symmetric Hessians.
    if radius is None:
        return None
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("invalid neighbourhood")
    d = np.zeros((2, len(xy), len(xy)))
    for i, center in enumerate(xy):
        delta = xy - center
        keep = np.linalg.norm(delta, axis=1) <= radius
        # A split into coincident copies must not give that neighbour extra votes.
        wt = np.sqrt(mass[keep])
        a = delta[keep]*wt[:, None]
        if np.linalg.matrix_rank(a) != 2 or np.linalg.cond(a) > 1e6:
            raise ValueError("insufficient independent neighbours")
        d[:, i, keep] = np.linalg.pinv(a)*wt
        d[:, i, i] -= d[:, i].sum(axis=1)
    return d


def _spline(t):
    # B, dB/dt, d²B/dt²
    p = np.maximum(2 - np.abs(t), 0)
    q = np.maximum(1 - np.abs(t), 0)
    return (p**3 - 4*q**3)/6, -np.sign(t)*(p*p - 4*q*q)/2, p - 4*q


class Surface:
    """Finite scalar-mass Gaussian (or tensor cubic B-spline) partition of unity."""

    def __init__(self, centers, coeff, *, kernel="gaussian", scale=None, mass=None, radius=None):
        self.centers = np.array(centers, dtype=float, copy=True)
        self.coeff = np.array(coeff, dtype=float, copy=True)
        n = len(self.centers)
        self.mass = np.ones(n) if mass is None else np.array(mass, dtype=float, copy=True)
        self.kernel = kernel
        if kernel not in ("gaussian", "cubic"):
            raise ValueError("kernel")
        self.scale = float((1/np.sqrt(3) if kernel == "gaussian" else 1.) if scale is None else scale)
        if (not n or self.centers.shape != (n, 2) or self.coeff.shape != (n, 2, 3)
                or self.mass.shape != (n,) or not np.all(self.mass > 0)
                or not np.isfinite(self.scale) or self.scale <= 0):
            raise ValueError("surface shape, mass or scale")
        for a in (self.centers, self.mass, self.coeff):
            if not np.isfinite(a).all():
                raise ValueError("nonfinite surface")
            a.flags.writeable = False
        self.radius = radius
        self.d = _stencil(self.centers, radius, self.mass)
        self.c = self.expand(self.coeff)

    def replace(self, coeff):
        return Surface(self.centers, coeff, kernel=self.kernel, scale=self.scale,
                       mass=self.mass, radius=self.radius)

    def expand(self, coeff):
        c = np.asarray(coeff, dtype=float)
        if c.shape != self.coeff.shape or not np.isfinite(c).all():
            raise ValueError("coefficient direction")
        if self.d is None:
            return c
        dx, dy = self.d
        x, y = c[..., 1], c[..., 2]
        q = np.stack((dx @ x, (dy @ x + dx @ y)/2, dy @ y), axis=-1)
        return np.concatenate((c, q), axis=-1)

    def transpose(self, bar):
        a = bar[..., :3].copy()
        if self.d is not None:
            dx, dy = self.d
            a[..., 1] += dx.T @ bar[..., 3] + dy.T @ bar[..., 4]/2
            a[..., 2] += dy.T @ bar[..., 5] + dx.T @ bar[..., 4]/2
        return a

    def _weights(self, x, y, second):
        if self.kernel == "gaussian":
            t = np.log(self.mass) - (x*x + y*y)/(2*self.scale**2)
            w = np.exp(t - t.max(axis=1, keepdims=True))
            w /= w.sum(axis=1, keepdims=True)
            # Softmax logits have a common quadratic term.
            def centered(u):
                return u - (w*u).sum(axis=1, keepdims=True)
            a, b = centered(-x/self.scale**2), centered(-y/self.scale**2)
            out = w, w*a, w*b
            return out + (w*centered(a*a), w*centered(a*b), w*centered(b*b)) if second else out

        h = self.scale
        p, px, pxx = _spline(x/h)
        q, qy, qyy = _spline(y/h)
        v = self.mass * p * q
        z = v.sum(axis=1, keepdims=True)
        if not np.all(z > 0):
            raise ValueError("outside spline support")
        w = v/z
        vx, vy = self.mass*px*q/h, self.mass*p*qy/h
        zx, zy = vx.sum(axis=1, keepdims=True), vy.sum(axis=1, keepdims=True)
        wx, wy = (vx - w*zx)/z, (vy - w*zy)/z
        if not second:
            return w, wx, wy

        def quotient(vij, cross):
            raw = self.mass*vij/h**2
            return (raw - w*raw.sum(axis=1, keepdims=True) - cross)/z
        return (w, wx, wy, quotient(pxx*q, 2*wx*zx),
                quotient(px*qy, wx*zy + wy*zx), quotient(p*qyy, 2*wy*zy))

    def _basis(self, points, second):
        x = points[:, 0:1] - self.centers[:, 0]
        y = points[:, 1:2] - self.centers[:, 1]
        w, wx, wy, *h = self._weights(x, y, second)
        p = np.stack([np.ones_like(x), x, y] + (
            [x*x/2, x*y, y*y/2] if self.d is not None else []), axis=-1)
        px, py = np.zeros_like(p), np.zeros_like(p)
        px[..., 1] = py[..., 2] = 1
        if self.d is not None:
            px[..., 3], px[..., 4] = x, y
            py[..., 4], py[..., 5] = x, y
        a, b, c = w[..., None], wx[..., None], wy[..., None]
        result = [a*p, b*p + a*px, c*p + a*py]
        if second:
            result += [h[0][..., None]*p + 2*b*px,
                       h[1][..., None]*p + b*py + c*px,
                       h[2][..., None]*p + 2*c*py]
            if self.d is not None:
                for j in (3, 4, 5):
                    result[j][..., j] += w
        return np.stack(result, axis=1)

    def jets(self, points, direction=None, *, second=False, parts=False):
        """Return field and variation, axes point, (1,x,y[,xx,xy,yy]), field. Optional weighted albedos."""
        p = np.asarray(points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError("points")
        coeff = [self.c] if direction is None else [self.c, self.expand(direction)]
        mat = np.concatenate(coeff, axis=1).transpose(0, 2, 1).reshape(-1, 2*len(coeff))
        out = np.empty((len(p), 6 if second else 3, mat.shape[1]))
        rho = np.empty((len(p), len(self.c))) if parts else None
        for i in range(0, len(p), 128):
            sl = slice(i, i + 128)
            basis = self._basis(p[sl], second)
            out[sl] = basis.reshape(*basis.shape[:2], -1) @ mat
            if parts:
                rho[sl] = np.einsum("bik,ik->bi", basis[:, 0], self.c[:, 1])
        return out[..., :2], out[..., 2:] if direction is not None else None, rho

    def adjoint(self, points, bar):
        """Adjoint of value, slope evaluation (fixed centres, widths, masses and stencil)."""
        acc = np.zeros_like(self.c)
        for i in range(0, len(points), 128):
            sl = slice(i, i + 128)
            basis = self._basis(points[sl], False)
            m = basis.reshape(-1, len(self.c)*self.c.shape[-1])
            acc += (m.T @ bar[sl].reshape(-1, 2)).reshape(len(self.c), -1, 2).transpose(0, 2, 1)
        return self.transpose(acc)
