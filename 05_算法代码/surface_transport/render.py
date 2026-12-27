"""Forward box splat and independent native detector quadrature, no visibility switches."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    s: float
    rows: int = 3
    cols: int = 4
    pitch: float = 1.
    xlim: tuple = (-3., 3.)
    light: tuple = (.25, -.35, 1.)

    def edges(self):
        if (not isinstance(self.rows, int) or not isinstance(self.cols, int)
                or self.rows < 1 or self.cols < 1 or self.pitch <= 0 or self.xlim[0] >= self.xlim[1]
                or not np.isfinite([self.s, self.pitch, *self.xlim]).all()):
            raise ValueError("detector")
        return tuple((np.arange(k + 1) - k/2)*self.pitch for k in (self.cols, self.rows))


def _light(a, cam):
    l = np.asarray(cam.light, dtype=float)
    if l.shape != (3,) or not np.isfinite(l).all() or l[2] <= 0:
        raise ValueError("light")
    l = l/np.linalg.norm(l)
    g = a[:, 1:3, 0]
    t = l[2] - g @ l[:2]
    den = np.sqrt(1 + (g*g).sum(axis=1))
    if (not np.isfinite(a).all() or np.any(t <= 0) or np.any(a[:, 0, 1] <= 0)
            or np.any(1 + cam.s*g[:, 0] <= 1e-8)):
        raise ValueError("dark, invalid material or singular projection")
    lam = t/den
    grad = -l[:2]/den[:, None] - (lam/den**2)[:, None]*g
    return lam, a[:, 0, 1:2]*grad


def _variation(jet, lam, grad):
    return lam*jet[:, 0, 1] + (grad*jet[:, 1:3, 0]).sum(axis=1)


def _grid(x, y):
    return np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)


def _count(n):
    if not isinstance(n, int) or n < 1:
        raise ValueError("positive integer resolution")


def push(field, cam, n=8, *, direction=None, residual=None, parts=False, ny=None):
    """Integrate each projected linear span exactly. n per pitch in x, ny midpoint rows."""
    _count(n)
    ny = n if ny is None else ny
    _count(ny)
    ue, ve = cam.edges()
    nx = int(np.ceil((cam.xlim[1] - cam.xlim[0])*n/cam.pitch))
    x = np.linspace(*cam.xlim, nx + 1)
    y = ve[0] + (np.arange(cam.rows*ny) + .5)*cam.pitch/ny
    p = _grid(x, y)
    a, b, patches = field.jets(p, direction, parts=parts)
    lam, grad = _light(a, cam)
    shape = (len(y), len(x))
    u = x + cam.s*a[:, 0, 0].reshape(shape)
    du = np.diff(u, axis=1)
    if (not np.all(du > 0) or np.any(u[:, 0] > ue[0]) or np.any(u[:, -1] < ue[-1])):
        raise ValueError("folded or missing footprint")
    # Rows x projected spans x bins. No inverse ray roots or primitive depth sort.
    t = np.clip((ue - u[:, :-1, None])/du[:, :, None], 0., 1.)
    width = du[:, :, None]*np.diff(t, axis=2)
    mid = (t[:, :, 1:] + t[:, :, :-1])/2
    scale = ny*cam.pitch
    left, right = width*(1 - mid)/scale, width*mid/scale
    if not np.allclose(width.sum(axis=1), cam.pitch, rtol=1e-11, atol=1e-13):
        raise ArithmeticError("flux")
    f = (a[:, 0, 1]*lam).reshape(shape)
    slope = np.diff(f, axis=1)/du

    def integrate(low, high):
        v = np.einsum("rkc,rk->rc", left, low) + np.einsum("rkc,rk->rc", right, high)
        return v.reshape(cam.rows, ny, cam.cols).sum(axis=1)

    out = {"image": integrate(f[:, :-1], f[:, 1:]), "samples": len(p)}
    if parts:
        q = (patches*lam[:, None]).reshape(*shape, -1)
        v = np.einsum("rkc,rki->rci", left, q[:, :-1]) + np.einsum("rkc,rki->rci", right, q[:, 1:])
        out["parts"] = v.reshape(cam.rows, ny, cam.cols, -1).sum(axis=1)
    if b is not None:
        df = _variation(b, lam, grad).reshape(shape)
        move = cam.s*b[:, 0, 0].reshape(shape)
        out["jvp"] = integrate(df[:, :-1] - slope*move[:, :-1], df[:, 1:] - slope*move[:, 1:])
    if residual is not None:
        r = np.asarray(residual, dtype=float)
        if r.shape != out["image"].shape or not np.all(np.isfinite(r)):
            raise ValueError("pixel cotangent")
        r = np.repeat(r, ny, axis=0)
        bf, bh = np.zeros(shape), np.zeros(shape)
        for sl, weights in ((slice(None, -1), left), (slice(1, None), right)):
            w = np.einsum("rkc,rc->rk", weights, r)
            bf[:, sl] += w
            bh[:, sl] -= cam.s*slope*w
        bar = np.zeros_like(a)
        bar[:, 0, 0], bar[:, 0, 1] = bh.ravel(), bf.ravel()*lam
        bar[:, 1:3, 0] = bf.reshape(-1, 1)*grad
        out["vjp"] = field.adjoint(p, bar)
    return out


def _inverse(field, cam, u, y):
    """Safeguarded Newton. Numerical guards check samples, not continuous visibility."""
    lo, hi = np.full_like(u, cam.xlim[0]), np.full_like(u, cam.xlim[1])
    x = np.clip(u, lo, hi)
    for k in range(50):
        a = field.jets(np.column_stack((x, y)))[0]
        j = 1 + cam.s*a[:, 1, 0]
        f = x + cam.s*a[:, 0, 0] - u
        if np.any(j <= 1e-8) or not np.isfinite(f).all():
            raise ValueError("nonmonotone ray")
        done = np.abs(f) <= 2e-13
        if np.all(done):
            return x, k + 1
        lo = np.where(f < 0, x, lo)
        hi = np.where(f > 0, x, hi)
        xn = x - f/j
        x = np.where(done, x, np.where((xn >= lo) & (xn <= hi), xn, (lo + hi)/2))
    raise ArithmeticError("ray residual")


def ray(field, cam, n=12, *, direction=None):
    """Direct native quadrature of the same continuous height graph, with implicit derivative."""
    _count(n)
    ue, ve = cam.edges()
    nodes, w = np.polynomial.legendre.leggauss(n)

    def axis(edges):
        return (edges[:-1, None] + (nodes + 1)*cam.pitch/2).ravel()

    uv = _grid(axis(ue), axis(ve))
    edge = _grid(np.asarray(cam.xlim), axis(ve))
    ends = (edge[:, 0] + cam.s*field.jets(edge)[0][:, 0, 0]).reshape(-1, 2)
    if np.any(ends[:, 0] > ue[0]) or np.any(ends[:, 1] < ue[-1]):
        raise ValueError("missing footprint")
    x, it = _inverse(field, cam, uv[:, 0], uv[:, 1])
    a, b, _ = field.jets(np.column_stack((x, uv[:, 1])), direction, second=direction is not None)
    lam, grad = _light(a, cam)

    def box(values):
        v = values.reshape(cam.rows, n, cam.cols, n)
        return np.einsum("iajb,a,b->ij", v, w, w)/4

    out = {"image": box(lam*a[:, 0, 1]), "samples": len(uv), "iterations": it}
    if b is not None:
        dx = -cam.s*b[:, 0, 0]/(1 + cam.s*a[:, 1, 0])
        fx = lam*a[:, 1, 1] + (grad*a[:, 3:5, 0]).sum(axis=1)
        out["jvp"] = box(_variation(b, lam, grad) + fx*dx)
    return out
