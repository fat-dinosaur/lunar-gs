"""Profile linear albedo and differentiate the regularized residual in native pixels."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.sparse import coo_matrix, diags, eye, kron, vstack
from .geometry import Rays, require

SIDE, N = 41, 3200
M = SIDE**2
D1 = diags([-np.ones(SIDE-1), np.ones(SIDE-1)], [0, 1], shape=(SIDE-1, SIDE))
D = vstack([kron(eye(SIDE), D1), kron(D1, eye(SIDE))]).tocsr()
REG = .004
PEN = (REG*(D.T@D)).tocsr()
ROW = np.repeat(np.arange(N, dtype=np.int32), 16)
SGN = np.repeat([-.5, .5], N//2)


def unit(v):
    a = np.asarray(v, float)
    require(a.shape == (2, 3) and np.isfinite(a).all(), "ENU array")
    norms = np.linalg.norm(a, axis=1)
    require((norms > 0.).all() and (a[:, 2] > 0.).all(), "nonzero upward directions")
    return np.repeat((a/norms[:, None]).T, 6400, axis=1)


@dataclass
class State:
    theta: np.ndarray
    loss: float
    sse: float
    grad: np.ndarray
    gram: np.ndarray
    normal: float
    neg: float
    # Only requested by numerical checks.
    residual: object = None
    jac: object = None
    matrix: object = None
    coef: object = None


def _factor(mat):
    # In this footprint each row involves only a small rectangle of nearby nodes.
    c = mat.tocoo()
    k = c.row-c.col
    keep = k >= 0
    width = int(k.max())
    require(width < 256, "unexpected native footprint")
    band = np.zeros((width+1, M), order="F")
    band[k[keep], c.col[keep]] = c.data[keep]
    fac = cholesky_banded(band, lower=True, overwrite_ab=True, check_finite=False)
    return lambda rhs: cho_solve_banded((fac, True), rhs, check_finite=False)


class Problem:
    def __init__(self, images, sun, view, width_m, center_m, geometry):
        require(type(images) is np.ndarray and images.dtype == np.float64 and
                images.shape == (2, 96, 96) and np.isfinite(images).all()
                and np.min(images) > 0., "two positive float64 native images")
        crops = images[:, 28:68, 28:68].reshape(2, -1)
        y = crops/np.max(crops, axis=1, keepdims=True)
        self.y = (y/y.mean(axis=1, keepdims=True)).ravel()
        self.sun, self.view = unit(sun), unit(view)
        self.rays = Rays(geometry, width_m, center_m)
        self.n_eval = 0
        self.max_normal = 0.

    def design(self, theta, cone):
        d, k, a = theta
        x, y, p, q, xp, yp, pp, qp = self.rays.intersect(d)
        ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
        require(min(ix.min(), iy.min()) >= -20 and max(ix.max(), iy.max()) < 20, "hat support")
        base = (iy+20)*SIDE+ix+20
        cols = np.stack((base, base+1, base+SIDE, base+SIDE+1), axis=1).ravel()
        u, v = x-ix, y-iy
        b = np.stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v), axis=1)
        db = np.stack((-xp*(1-v)-yp*(1-u), xp*(1-v)-yp*u,
                       -xp*v+yp*(1-u), xp*v+yp*u), axis=1)
        sx, sy, sz = self.sun
        vx, vy, vz = self.view
        t = 1.+p*p+q*q
        nr = np.sqrt(t)
        dn = (p*pp+q*qp)/t
        i, e = sz-sx*p-sy*q, vz-vx*p-vy*q
        require((i > .01*nr).all() and (e > .01*nr).all(), "unlit candidate")
        ii, ee = -sx*pp-sy*qp, -vx*pp-vy*qp
        z = np.log((i+e)/((sz+vz)*nr))
        dz = (ii+ee)/(i+e)-dn
        dl = ii/i-dn-k*dz
        # Exactly independent of exponent at d=0. k in [0,1] for all branches.
        light = .25*(i/(sz*nr))*np.exp(a*np.repeat(SGN, 4)-k*z)
        vals = b*light[:, None]
        dd = (db+dl[:, None]*b)*light[:, None]
        dk = -(dz if cone else z)[:, None]*vals
        return cols, vals.ravel(), dd.ravel(), dk.ravel()

    def evaluate(self, theta, *, cone=False, inspect=False):
        theta = np.asarray(theta, float)
        d, k, a = theta
        require(-3. <= d <= 3. and 0. <= k <= 1. and -2. <= a <= 2. and
                (not cone or (d == 0. and k == 0.)), "parameter bounds")
        self.n_eval += 1
        col, val, dd, dk = self.design(theta, cone)
        mat = coo_matrix((val, (ROW, col)), shape=(N, M)).tocsr()
        h = mat.T@mat+PEN
        solve = _factor(h)
        rhs = mat.T@self.y
        coef = solve(rhs)
        normal = float(np.max(abs(h@coef-rhs))/max(1., np.max(abs(rhs))))
        require(normal < 2.e-10, "profile solve")
        self.max_normal = max(self.max_normal, normal)
        pred = mat@coef
        r = pred-self.y
        pen = D@coef
        sse = float(r@r)
        loss = sse+REG*float(pen@pen)

        # C = A' c, T = A'^T r. Use the original 16 contributions per pixel.
        w = coef[col]
        c = np.column_stack(((dd*w).reshape(N, 16).sum(1), (dk*w).reshape(N, 16).sum(1), SGN*pred))
        rr = np.repeat(r, 16)
        t = np.column_stack((np.bincount(col, dd*rr, minlength=M),
                             np.bincount(col, dk*rr, minlength=M), mat.T@(r*SGN)))
        u = mat.T@c
        invu, invt = np.split(solve(np.column_stack([u, t])), 2, axis=1)
        gram = c.T@c-u.T@invu+t.T@invt
        grad = c.T@r
        require(np.isfinite(loss) and np.isfinite(gram).all() and np.isfinite(grad).all(),
                "profile overflow")
        state = State(theta.copy(), loss, sse, grad, .5*(gram+gram.T),
                      normal, float(np.mean(coef < 0.)))
        if inspect:
            state.coef, state.matrix = coef, mat
            state.residual = np.r_[r, np.sqrt(REG)*pen]
            state.jac = np.vstack((c-mat@(invu+invt), -np.sqrt(REG)*(D@(invu+invt))))
        return state
