"""R044 independent camera, ray quadratic, and complex-step entropy fit.

All geometry and fields in this file are read off grid.md, not imported from
the estimator. The only caller importing the estimator is geometry.py.
"""
import numpy as np

EPS = 1.e-22
HEIGHTS = ((.19, -.26, 0, 0, 0), (-.22, .28, .038, -.021, -.034),
           (.31, .08, -.028, .037, .045))
VIEWS = ((12, 0), (32, 51), (42, 141))
PHASES = np.array([(0, 0), (.5, .5), (.11, -.29), (-.43, .17),
                   (.25, .4), (-.06, -.47), (.38, -.23), (-.32, .31)])
D = 60.
A = 9 / 16
BETA = np.array([.7, -.85, 1.42])
AMPLITUDE = np.array([.22, .16, .08])
K = np.array([[1.2, -1.8, 3.1], [-.4, 2.15, 1.45]])


def signal(x, h=0.):
    coeff = AMPLITUDE * np.exp(-.5 * A * h**2 * np.sum(K**2, axis=0))
    return .49 + np.sin(x @ K + BETA) @ coeff


def quadrature(h, n):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    offsets = .45 * h * np.array(np.meshgrid(nodes, nodes)).reshape(2, -1).T
    return offsets, np.outer(weights, weights).ravel() / 4


def motion(x, v):
    u, w = x[..., 0], x[..., 1]
    if v == 0:
        return np.ones_like(u), np.zeros_like(x)
    if v == 1:
        return u - .4 * w, np.broadcast_to([1., -.4], x.shape)
    phase = .21 + .67 * u - .45 * w
    return np.cos(phase), np.sin(phase)[..., None] * np.array([-.67, .45])


class Scene:
    def __init__(self, surface, angle, v):
        a, b, c, d, e = HEIGHTS[surface]
        self.p = np.array([a, b])
        self.W = np.array([[c, d], [d, e]])
        t, p = np.deg2rad(VIEWS[angle])
        ct, st, cp, sp = np.cos(t), np.sin(t), np.cos(p), np.sin(p)
        # 3D orthogonal camera frame, positive axis toward the camera.
        self.R = np.array([[ct * cp, ct * sp, -st], [-sp, cp, 0], [st * cp, st * sp, ct]])
        self.v = v

    def project(self, x, t):
        v, grad = motion(x, self.v)
        z = (self.p * x).sum(-1) + .5 * np.sum((x @ self.W) * x, axis=-1) + t * v
        world = np.concatenate([x, z[..., None]], axis=-1)
        xyz = world @ self.R.T
        ds = self.p + x @ self.W + t * grad
        dxyz = self.R[:, :2] + self.R[:, 2, None] * ds[..., None, :]
        rho = 1. - xyz[..., 2:] / D
        screen = xyz[..., :2] / rho
        J = (dxyz[..., :2, :] + screen[..., None] * dxyz[..., 2:3, :] / D) / rho[..., None]
        return screen, J

    def truth(self, q, h):
        # World point = b + r * d.  At t=0 the ray-plane/quadratic intersection
        # solves A2*r^2 + B*r + C = 0. The small root also handles A2=0.
        b = q @ self.R[:2, :]
        d = D * self.R[2] - b
        x, step = b[..., :2], d[..., :2]
        a2 = -.5 * ((step @ self.W) * step).sum(-1)
        linear = d[..., 2] - ((x @ self.W + self.p) * step).sum(-1)
        constant = b[..., 2] - ((.5 * (x @ self.W) + self.p) * x).sum(-1)
        root = np.sqrt(linear**2 - 4 * a2 * constant)
        assert np.min(root) > 0 and np.min(linear) > 0
        r = -2 * constant / (linear + root)
        x = x + r[..., None] * step
        dr = motion(x, self.v)[0] / root
        xc = x + 1j * EPS * (dr[..., None] * step)
        y, raw = signal(xc, h), signal(xc)
        return np.stack([y.real, y.imag / EPS, raw.real, raw.imag / EPS], axis=-1)


def full_entropy(projected, q, h):
    """Solve ten unnormalized equations, including an intercept, with complex t."""
    z = (projected - q) / h
    # The compact taper has zero value and first variation on its exterior.
    j, i = np.where((z.real**2).sum(-1) < 36)
    assert min(i.min(), j.min()) >= 2 and max(i.max(), j.max()) <= z.shape[0] - 3
    r2 = (z[j, i]**2).sum(-1)
    prior = (1 - r2 / 36)**4 * np.exp(-r2 / (2 * A))
    # Distinct construction of five-point inverse-heat rows via monomials.
    u, v = z[j + np.array([[0], [0], [0], [-1], [1]]),
             i + np.array([[0], [-1], [1], [0], [0]])].transpose(2, 0, 1)
    stencil = np.array([1 + 2 * A, -A/2, -A/2, -A/2, -A/2])
    F = np.stack([stencil @ (u**x * v**(degree - x))
                  for degree in range(4) for x in range(degree, -1, -1)], axis=1)
    # Unnormalized moment equation: F^T (prior * exp(F alpha)) = e0.
    e = np.eye(10)[0]
    alpha = -e * np.log(prior.real.sum())
    fr = F.real.copy()
    for _ in range(40):
        w = prior.real * np.exp(fr @ alpha)
        residue = w @ fr - e
        if np.linalg.norm(residue, np.inf) <= 5.e-15:
            break
        delta = np.linalg.solve((fr.T * w) @ fr, residue)
        alpha -= delta
    else:
        raise ArithmeticError("reference iteration failed")
    # Re-equilibrate at a complex perturbation, no analytic KKT tangent used.
    for _ in range(3):
        w = prior * np.exp(F @ alpha)
        alpha = alpha - np.linalg.solve((F.T * w) @ F, w @ F - e)
    w = prior * np.exp(F @ alpha)
    residual = w @ F - e
    assert min(w.real) > 0 and max(abs(residual.real)) < 1.e-13
    assert h * max(abs(residual.imag)) / EPS < 1.e-10
    return (j, i), w.real, w.imag / EPS, fr[:, 1:], F[:, 1:].imag / EPS
