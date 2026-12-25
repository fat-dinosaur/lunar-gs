"""Nonlinear, fully profiled periodic rows. No fitted heights or input files."""
import numpy as np

from response import kappa, ray

DELTA = .045
S = 1./(2.+np.exp(.5/.60**2))
LAM = 1/3


def psi(e):
    return e/np.hypot(1., e/DELTA)


def inv_psi(r):
    return r/np.sqrt(1.-(r/DELTA)**2)


def color_solution(f, xi, ell, gamma, u, v):
    if gamma == 0:
        t = u/xi
    else:
        lo, hi = 0., DELTA*xi/(max(f, 1-f)*gamma*ell)
        for _ in range(48):
            t = (lo+hi)*.5
            q = gamma*ell*t/xi
            if xi*t+inv_psi(q*(1-f))+inv_psi(q*f) > u:
                hi = t
            else:
                lo = t
        t = (lo+hi)*.5
    w = v+inv_psi(f*gamma*ell*t/xi)-t*f*(1-xi)
    return w, t


def design(h, normalized=False):
    """Rows on a torus, C(h)c is the exact nonlinear prediction."""
    identity = np.eye(len(h))
    C = np.empty_like(identity)
    for i in range(len(h)):
        j = (np.arange(-1, 2)+i) % len(h)
        for m in range(len(h)):
            C[i, m] = ray([S, 1.-2*S, S], identity[m, j], h[j],
                          normalized=normalized)[0]
    return C


def fit_color(C, D, y, gamma):
    """Newton from the target, independent of the analytic stationary point."""
    c = y.copy()

    def loss(x):
        e = C@x-y
        return (e*e/(1.+np.hypot(1., e/DELTA))).sum()+.5*gamma*x@D@x

    for _ in range(80):
        e = C@c-y
        grad = C.T@psi(e)+gamma*D@c
        if np.linalg.norm(grad, np.inf) < 1.e-13:
            if min(c) <= -.5 or max(c) >= 1.5:
                raise ArithmeticError("color bound active")
            return c, float(loss(c)), float(np.linalg.norm(grad, np.inf))
        H = C.T@(C/np.hypot(1., e[:, None]/DELTA)**3)+gamma*D
        step = np.linalg.solve(H, grad)
        alpha = 1.
        while loss(c-alpha*step) > loss(c)-1.e-4*alpha*grad@step+1.e-17:
            alpha /= 2.
            if alpha < 1.e-10:
                raise ArithmeticError("backtracking failed")
        c -= alpha*step
    raise ArithmeticError("no color convergence")


def check(pattern, gamma):
    B = np.array([int(s) for s in pattern]*2, dtype=float)
    f = B.mean()
    X = B-f
    n = len(B)
    v, u = .5, .25
    y = v+u*B
    eye = np.eye(n)
    D = 2*eye-np.roll(eye, 1, axis=0)-np.roll(eye, -1, axis=0)
    ell = float(X@D@X/(X@X))
    xi = 1.-S*ell
    w, t = color_solution(f, xi, ell, gamma, u, v)
    h = np.zeros(n)
    C = design(h)
    c, loss, res = fit_color(C, D, y, gamma)
    np.testing.assert_allclose(D@X, ell*X, rtol=0, atol=1.e-14)
    np.testing.assert_allclose(C, eye-S*D, rtol=0, atol=1.e-14)
    np.testing.assert_allclose(c, w+t*B, rtol=0, atol=1.e-11)
    expected = -LAM*kappa(.5)*gamma*ell*t**2*(1-xi)*(1-2*f)*X
    J = np.empty_like(eye)
    for i in range(n):
        j = (np.arange(-1, 2)+i) % n
        for m in range(n):
            J[i, m] = ray([S, 1.-2*S, S], c[j], h[j], dh=eye[m, j])[1]
    grad = J.T@psi(C@c-y)
    np.testing.assert_allclose(grad, expected, rtol=0, atol=2.e-14)
    eps = 1.e-4
    # Only the photometric and color terms are profiled. Height penalties
    # even in h have vanishing derivative at the origin.
    lp, lm = [fit_color(design(s*eps*X), D, y, gamma)[1] for s in (1., -1.)]
    fd = (lp-lm)/(2*eps)
    np.testing.assert_allclose(fd, expected@X, rtol=0, atol=2.e-11)
    np.testing.assert_allclose(design(.4*X, normalized=True), C, atol=1.e-14, rtol=0)
    if gamma > 0 and f != .5:
        # Add anchor and one-dimensional periodic bending in z=h/g.
        penalty = .5*(eps/1.5)**2*(.00020*X@X+.00065*(D@X)@(D@X))
        if not min(lp, lm)+penalty < loss < max(lp, lm)+penalty:
            raise ArithmeticError("expected a strict descent direction")
    else:
        penalty = None
    return dict(color_base=w, color_contrast=t, stationary_inf=res, eigen_K=xi,
                gradient_per_m=grad[:len(pattern)].tolist(), predicted_per_m=expected[:len(pattern)].tolist(),
                directional=float(expected@X), directional_fd=float(fd),
                zero_loss=loss, plus_loss=lp, minus_loss=lm, height_penalty=penalty)


def run():
    return {p: {str(g): check(p, g) for g in (0., .025)} for p in ("100", "110", "10")}
