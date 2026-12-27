"""Geometric and numerical diagnostics, excluded from standalone time."""
import numpy as np
from pit_inverse import fit
from pit_inverse.optics import check, X, Y, SIDE, SIGMA, CUTOFF


def maxabs(v):
    return float(np.max(abs(v), initial=0.))


def normal_bound(a):
    """Analytic condition upper bound in real arithmetic, evaluated in float64."""
    n = a.shape[1]
    row = a.sum(axis=1).A1
    col = a.sum(axis=0).A1
    check(row.min() > 0 and np.min(a.data) > 0, "positive light")
    y = row/np.sqrt(n)
    scale = np.linalg.norm(y)
    cross = np.linalg.norm(a.T@(y/scale)-scale/np.sqrt(n))
    gap = 4.*np.sin(np.pi/(2*SIDE))**2
    inv = 1/scale**2+(1+(cross/scale)**2)/(fit.LAMBDA*gap)
    return float(inv*(row.max()*col.max()+8*fit.LAMBDA)), int(np.count_nonzero(col == 0.))


def spectrum(a):
    """Direct eigensolve for the reference checks only."""
    mat = (a.T@a+fit.LAMBDA*fit.K).toarray()
    check(maxabs(mat-mat.T) < 1.e-12, "symmetry")
    ev = np.linalg.eigvalsh(mat)
    upper, empty = normal_bound(a)
    check(ev[0] > 0 and ev[-1]/ev[0] <= upper*(1.+1.e-9), "spectral bound")
    return dict(lo=float(ev[0]), hi=float(ev[-1]), condition=float(ev[-1]/ev[0]),
                condition_bound=upper, empty_columns=empty)


def _brute(op, jets):
    """Independent all-node Mahalanobis distance, no bounding boxes."""
    _, _, _, uv, a, b, c, d, _, _ = jets
    jmat = np.stack([a, b, c, d], axis=1).reshape(-1, 2, 2)
    inv = np.linalg.inv(jmat)
    f = op.frame
    s = op.gauss
    token = np.sort(op.sub*len(X)+s.cols)
    stored, count = [], 0
    loss, sep = [], np.inf
    for i in range(0, len(f.u), 64):
        sl = slice(i, i+64)
        du = f.u[sl, None]-uv[0]
        dv = f.v[sl, None]-uv[1]
        dx = du*inv[:, 0, 0]+dv*inv[:, 0, 1]
        dy = du*inv[:, 1, 0]+dv*inv[:, 1, 1]
        r = np.hypot(dx, dy)/SIGMA
        sep = min(sep, float(np.min(abs(r-CUTOFF))))
        keep = r <= CUTOFF
        code = np.flatnonzero(keep)+i*len(X)
        check(np.array_equal(code, token[count:count+len(code)]), "ellipse membership")
        count += len(code)
        raw = np.exp(-.5*r*r)
        mass = raw.sum(axis=1)
        raw[~keep] = 0.
        total = raw.sum(axis=1)
        loss.extend(1.-total/mass)
        stored.extend((raw/total[:, None])[keep]/4.)
    check(count == len(op.sub), "incomplete brute coverage")
    idx = np.argsort(op.sub*len(X)+s.cols)
    err = maxabs(s.values[idx]-stored)
    check(err < 5.e-14, "normalization")
    return dict(finite_tail_mean=float(np.mean(loss)), finite_tail_max=float(max(loss)),
                closest_sigma=sep, weight_error=err, entries=count)


def sample(op, shape, depth, exhaustive=False):
    f, s = op.frame, op.gauss
    sub, j, w = op.sub, s.cols, s.values
    check(np.array_equal(s.rows, f.pixel[sub]) and np.min(w) > 0., "index or weight")
    mass = np.bincount(sub, w, minlength=len(f.u))
    raw = np.hypot(op.gx-X[j], op.gy-Y[j])/SIGMA
    alpha = np.exp(-.5*raw**2)
    total = np.bincount(sub, alpha, minlength=len(f.u))
    check(raw.max() <= CUTOFF+1.e-11 and maxabs(mass-.25) < 2.e-13 and
          total.min() > 1.e-8 and maxabs(.25*alpha/total[sub]-w) < 1.e-13, "weights")
    dc = maxabs(s.base@np.ones(len(X))-1.)
    check(dc < 2.e-13 and maxabs(fit.GRAD@np.ones(len(X))) == 0., "constant field")
    jets = f.jets(depth, shape)
    _, _, _, _, a, b, c, d, az, det = jets
    # Closed form singular values. sigma_min = |det|/sigma_max avoids subtraction.
    big = .5*(np.hypot(a+d, c-b)+np.hypot(a-d, c+b))
    small = abs(det)/big
    stretch = np.hypot(d*az[0]-b*az[1], a*az[1]-c*az[0])/abs(det)
    x, y, p, q = f.hits(depth, shape)
    check(maxabs(p-op.p) < 1.e-13 and maxabs(q-op.q) < 1.e-13, "ray mismatch")
    x, y = x[sub], y[sub]
    center, tangent, corrected = [np.hypot(x-u, y-v) for u, v in
                                  ((X[j], Y[j]), (op.gx, op.gy), (op.tx, op.ty))]
    near = (x-shape.cx)**2+(y-shape.cy)**2 <= (2.*shape.w)**2
    def avg(val, mask=None):
        if mask is not None:
            return np.average(val[mask], weights=w[mask])
        return w@val/f.n
    rec = dict(n=len(w), coverage_min=float(total.min()), dc_max=dc,
               sub_dc_max=maxabs(4.*mass-1.), sigma_min=float(small.min()),
               cond_j_max=float(max(big/small)), stretch_max=float(stretch.max()),
               det_min=float(np.min(abs(det))), near_mass=float(np.sum(w[near])/f.n),
               max_r_sigma=float(raw.max()), worse=float(avg((corrected-tangent) > 1.e-9)),
               worse_um=float(avg((corrected-tangent) > 1.e-6)),
               harm_max=float(np.max(corrected-tangent)))
    for key, err in zip(("center", "tangent", "transport"),
                        (center, tangent, corrected), strict=True):
        rec[key+"_rms"] = float(np.sqrt(avg(err*err)))
        rec[key+"_max"] = float(err.max())
        rec[key+"_near_rms"] = float(np.sqrt(avg(err*err, near)))
    return rec, (_brute(op, jets) if exhaustive else None)


def fixture():
    """Dimensionless artificial projection with compensation overshoot."""
    beta = 1.28*np.sqrt(np.e)
    h = lambda x: -3.*np.exp(-x*x/32.)
    dh = lambda x: -x*h(x)/16.
    f = lambda x: 16.*(x+beta*h(x))
    r, c = -3., -4.
    jac = 16.*(1.+beta*dh(c))
    g = c+(f(r)-f(c))/jac
    t = g-16*beta*(h(g)-h(c)-dh(c)*(g-c))/jac
    check(.6 < jac < 1. and abs(g-c) < CUTOFF*SIGMA and
          (t-r)*(g-r) < 0. and abs(t-r) > abs(g-r), "counterexample")
    # The uninformative profile has all ties. No spurious interior refinement.
    val, k, edge = fit.minimize(fit.DEPTH, np.zeros((len(fit.DEPTH), 1)))
    check(val[0] == -1. and k[0] == 0 and edge[0], "flat objective tie")
    return dict(g=float(g), t=float(t), ray=r, jac=float(jac),
                tangent_abs=float(abs(g-r)), transport_abs=float(abs(t-r)))
