"""Deterministic boundary, covariance, cone and action tests; no development samples."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE
import numpy as np
from scipy.integrate import quad
from scipy.linalg import qr
from scipy.special import ndtr, ndtri
from guarded_detail.operators import J, SIZE, factor, stress, metrics, remove
from morph_linear.contrasts import triple
from paired_shape import pairs, candidates, predict
from paired_shape.evidence import DELTA, PHASE, MIX
from paired_shape.split import (R, C, CORE, RADIUS, MASS, basis, reserve, quantile,
                                angular_bound, cert)


def geometry():
    bands, q, _ = basis(RADIUS)
    assert bands.shape == (112, 4225)
    np.testing.assert_allclose(bands@bands.T, np.eye(len(bands)), atol=1.e-14)
    np.testing.assert_allclose((bands-q@(q.T@bands))@J.T, 0., atol=1.e-14)
    a = np.sin(C*.9+R*.6)+np.exp(-.05*(C**2+R**2))
    b = np.cos(.96*C-.1*R)-np.sin(.55*C+1.5*R)
    d = np.stack([reserve(u, RADIUS) for u in (a, b)])
    assert np.max(abs(d.reshape(2, -1)[:, ~CORE])) == 0
    np.testing.assert_allclose(d.reshape(2, -1)@J.T, 0., atol=5.e-14)
    q = triple(d)
    latent = []
    for L in (factor, stress):
        z = L(q).reshape(3, 2, -1)
        latent.append(z@z.swapaxes(-2, -1))
        np.testing.assert_allclose(z@L(bands.reshape(-1, *SIZE)).reshape(len(bands), -1).T,
                                   0., atol=5.e-15)
    # Counterexample: frequency and affine projection alone, no 8-cell guard.
    u, _ = qr(np.vstack([J, bands]).T, mode="economic")
    seed = np.zeros(4225)
    seed[0] = 1.
    bad = (seed-u@(u.T@seed)).reshape(SIZE)
    leak = abs(triple(bad).reshape(3, -1)@bands.T).max(axis=1)
    assert leak[0] < 1.e-15 and min(leak[1:]) > 1.e-10
    print("edge counterexample", leak)
    return np.stack(latent)


def tails():
    assert .01+DELTA+PHASE+12*MASS+.0099+.0001 <= .05+1.e-16
    angles = np.array([0., .1, 1., 2., np.pi])
    zz = quantile(angles)
    assert abs(zz[0]+ndtri(MASS)) < 1.e-8 and np.all(np.diff(zz)>0.)
    for theta, z in zip(angles, zz, strict=True):
        # Numerical polar integration, including the two sectors nearest the endpoints.
        flank = quad(lambda u: np.exp(-.5*(z/np.cos(u))**2), 0., np.pi/2)[0]
        p = (2*flank+theta*np.exp(-.5*z*z))/(2*np.pi)
        assert MASS-1.e-10 < p <= MASS
    # Adaptive choice among orthogonal axes cannot use a fixed-axis one-sided quantile.
    assert 1.-ndtr(-ndtri(MASS))**2 > MASS
    assert 1.-ndtr(-ndtri(MASS))**2 < .003
    slopes = np.array([[1., -.25], [.4, .4], [-.25, 1.]])
    m = pairs(slopes)
    assert not (slopes > 0.).all(axis=0).any()
    assert (slopes@m.T > 0.).all(axis=0).any()
    a = slopes@m.T
    r = np.stack([(m*m).sum(axis=1), (m[:, 0]+.4*m[:, 1])**2])
    t = candidates(a, r)[0]
    best = np.min(t*(2*a[:2]-t*r), axis=0)
    for s in np.linspace(0., 1., 401):
        assert np.all(best >= np.min(s*(2*a[:2]-s*r), axis=0)-1.e-13)


def check_cov(cov):
    more = np.array([[[1., -.7], [-.7, 2.]], [[2., .6], [.6, 1.]]])
    for v in (cov, more[:, None, :, :], np.zeros_like(cov)):
        for lo, hi in ((0., 1.), (.4, .6), (1., 1.)):
            end = np.stack([v[0]+t*(v[1]-v[0]) for t in (lo, hi)])
            theta = angular_bound(end)
            u = cert(v, lo, hi, MIX, False)
            for t in np.linspace(lo, hi, 51):
                mat = v[0]+t*(v[1]-v[0])
                b = np.sqrt(np.maximum(mat[:, 0, 0]*mat[:, 1, 1], 0.))
                cos = np.divide(mat[:, 0, 1], b, out=-np.ones_like(b), where=b>0)
                exact = np.arccos(cos.clip(-1, 1))
                assert (theta >= exact-1.e-12).all()
                sd = np.sqrt(np.maximum(np.einsum("mi,aij,mj->am", MIX, mat, MIX), 0.))
                assert np.min(u-quantile(exact)[:, None]*sd) >= -1.e-14


def fixtures():
    plane = 3.+C*.017-R*.02
    for goal in ("signed", "strict"):
        out, v = predict(plane.copy(), goal=goal)
        assert not v["coherent"] and not v["moved"] and v["lb"] == [0., 0.]
        assert np.array_equal(out["plane"], out["update"])
    x = 8*np.cos(2*np.pi*(C*14+R*7)/65)
    y = x+plane
    out, info = predict(y)
    assert info["moved"] and info["amp_gain_lb_m"] > 0
    gain = metrics(out["plane"]-x)-metrics(out["update"]-x)
    assert min(gain-info["lb"]) > -1.e-10
    assert np.max(abs(remove(y)-remove(x))) < 1.e-12
    for bad in (np.zeros((64, 65)), np.full(SIZE, np.nan), y.astype(np.float32)):
        try:
            predict(bad)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    tails()
    check_cov(geometry())
    fixtures()
    print("geometry, tails, mixtures, covariance, boundary and public API passed")
