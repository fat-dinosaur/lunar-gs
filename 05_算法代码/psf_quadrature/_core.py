"""E017 screen moments. No scene, material, camera or truth dependencies."""
from functools import lru_cache
import math

import numpy as np

from . import METHODS, Kernel, Rejected

RESERVE = 2.**-20


def require(ok, why):
    if not ok:
        raise Rejected(why)


def moments(area, degree=10):
    """Moments of 0.75*Z + U, Z truncated at +/-8, U uniform or absent."""
    phi8 = math.exp(-32.)/math.sqrt(2*math.pi)
    boundary = 2*phi8/math.erf(8/math.sqrt(2.))
    gaussian = [1.]+[0.]*degree
    out = gaussian.copy()
    width = .45 if area else 0.
    for k in range(2, degree+1, 2):
        gaussian[k] = (k-1)*gaussian[k-2]-boundary*8.**(k-1)
        out[k] = math.fsum(math.comb(k, j)*.75**j*gaussian[j]*width**(k-j)/(k-j+1)
                           for j in range(0, k+1, 2))
    return np.asarray(out)


@lru_cache(maxsize=6)
def basis(d, area):
    """Whiten using only the moments of the exact target distribution."""
    mu = moments(area, 2*d)
    ij = np.array([(s-j, j) for s in range(1, d+1) for j in range(s+1)])
    i, j = ij.T
    mean = mu[i]*mu[j]
    gram = mu[i[:, None]+i]*mu[j[:, None]+j]-np.outer(mean, mean)
    L = np.linalg.cholesky(gram)
    T = np.linalg.solve(L, np.eye(len(i))).T
    for v in (ij, mean, T):
        v.setflags(write=False)
    return ij, mean, T, float(mu[2])


def features(z, dz, d, ij):
    # Include zero powers. No division by a coordinate at integer phases.
    x, y = z.T
    dx, dy = dz.T
    i, j = ij.T
    px = np.empty((d+1, len(x)))
    py = np.empty_like(px)
    px[0] = py[0] = 1.
    for r in range(1, d+1):
        px[r], py[r] = px[r-1]*x, py[r-1]*y
    left, right = px[i], py[j]
    B = left*right
    dB = i[:, None]*px[np.maximum(0, i-1)]*right*dx
    dB += j[:, None]*py[np.maximum(0, j-1)]*left*dy
    return B.T.copy(), dB.T.copy()


def prior(s, ds, variance):
    # 1 - u^4 factored at the cutoff.  ds is h times the true derivative.
    u = s/36.
    denom = (36.-s)*(1.+u)*(1.+u*u)
    return (-s/(2*variance)+4*np.log(denom/36.),
            -ds/(2*variance)-16.*u**3*ds/denom)


def soft(t):
    a = t.max()
    v = np.exp(t-a)
    total = v.sum()
    return v/total, a+np.log(total)


def centered(w, F):
    mu = w@F
    C = F-mu
    return mu, C, (C.T*w)@C


def tangent(w, score):
    return w*(score-w@score)


def positive(logr, dl, r, dr, F, dF):
    """Reserve mass before the KL solve. v is the remaining distribution."""
    ratio = RESERVE/(1.-RESERVE)
    G = F+ratio*(r@F)
    dG = dF+ratio*(dr@F+r@dF)
    require((G.min(axis=0) < 0).all() and (G.max(axis=0) > 0).all(),
            "one-sided or constant feature")
    dual = np.zeros(F.shape[1])
    for it in range(81):
        v, obj = soft(logr+G@dual)
        g, C, H = centered(v, G)
        err = np.max(abs(g))
        if err <= 2.e-14:
            break
        require(it < 80, "dual iteration budget")
        step = np.linalg.solve(H, g)
        slope = g@step
        require(np.isfinite(slope) and slope > 0., "dual curvature")
        for j in range(44):
            scale = 2.**(-j)
            proposal = dual-scale*step
            p, cost = soft(logr+G@proposal)
            if (cost <= obj-1.e-4*scale*slope or
                    (slope < 1.e-10 and np.max(abs(p@G)) < .85*err)):
                dual = proposal
                break
        else:
            raise Rejected("dual line search")
    score = dl+dG@dual
    ddual = np.linalg.solve(H, -v@dG-C.T@(v*score))
    dv = tangent(v, score+G@ddual)
    w = RESERVE*r+(1.-RESERVE)*v
    dw = RESERVE*dr+(1.-RESERVE)*dv
    require((w > 0.).all(), "nonpositive final weight")
    return w, dw, v, H, it


def signed(r, dr, F, dF):
    """Minimum weighted square change. No clipping or weight truncation."""
    mu, C, H = centered(r, F)
    dmu = dr@F+r@dF
    dC = dF-dmu
    cross = (C.T*r)@dC
    dH = (C.T*dr)@C+cross+cross.T
    beta = np.linalg.solve(H, -mu)
    dbeta = np.linalg.solve(H, -dmu-dH@beta)
    tilt = 1.+C@beta
    return r*tilt, dr*tilt+r*(dC@beta+C@dbeta), r, H, 1


def condition(H):
    eig = np.linalg.eigvalsh((H+H.T)*.5)
    require(eig[0] > 0. and np.isfinite(eig).all(), "rank or definiteness")
    return float(eig[-1]/eig[0])


def compute(P, dP, q, h, d, area, strict):
    ij, target, T, var = basis(d, area)
    z = (P-q)/h
    radius2 = (z*z).sum(axis=-1)
    index = np.nonzero(radius2 < 36.)
    require(len(index[0]) > len(ij), "too few active samples")
    for n, v in zip(z.shape[:2], index):
        require(v.min() > 0 and v.max() < n-1, "support touches array boundary")
    # All differentials below are scaled by h, protecting tiny grid spacings.
    z, dz = z[index], dP[index]
    B, dB = features(z, dz, d, ij)
    F, dF = (B-target)@T, dB@T
    logr, dl = prior(radius2[index], 2*(z*dz).sum(axis=1), var)
    r, _ = soft(logr)
    require((r > 0.).all(), "prior underflow")
    dr = tangent(r, dl)
    if strict:
        w, delta, measure, H, it = positive(logr, dl, r, dr, F, dF)
    else:
        w, delta, measure, H, it = signed(r, dr, F, dF)
    scaled = condition(H)
    cond = condition(centered(measure, B)[2])
    require(cond < 1.e14, "covariance condition")
    dw = delta/h
    require(np.isfinite(w).all() and np.isfinite(dw).all(), "nonfinite solution")
    residual = float(max(abs(w.sum()-1.), np.max(abs(w@B-target))))
    err = float(max(abs((h*dw).sum()), np.max(abs((h*dw)@B+w@dB))))
    require(residual <= 1.e-12, "raw moment residual")
    require(err <= 1.e-8, "raw tangent residual")
    return Kernel(index, w, dw, residual, cond, it, err, scaled)


def solve(P, dP, q, h, *, area, method):
    require(isinstance(area, (bool, np.bool_)), "area must be boolean")
    require(isinstance(method, str) and method in METHODS, "unknown method")
    try:
        require(not any(np.iscomplexobj(a) or np.ma.isMaskedArray(a) for a in (P, dP, q, h)),
                "expected real unmasked inputs")
        P, dP, q = (np.asarray(x, dtype=np.float64) for x in (P, dP, q))
        require(np.ndim(h) == 0 and not isinstance(h, (bool, np.bool_)), "scalar spacing")
        h = float(h)
        require(P.ndim == 3 and P.shape[-1] == 2 and P.shape == dP.shape and q.shape == (2,),
                "projection dimensions")
        require(np.isfinite(P).all() and np.isfinite(dP).all() and np.isfinite(q).all()
                and np.isfinite(h) and h > 0., "nonfinite projection or invalid spacing")
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            return compute(P, dP, q, h, int(method[-1]), bool(area), method.startswith("positive"))
    except Rejected:
        raise
    except (np.linalg.LinAlgError, ArithmeticError) as exc:
        raise Rejected("singular solve or numerical range") from exc
    except (ValueError, TypeError) as exc:
        raise Rejected("invalid numeric inputs") from exc
