"""Synthetic E017 unit checks: truncated moments, fixed-screen JVP, and failures."""
from itertools import product
from math import comb, erf, exp, pi, sqrt
from pathlib import Path
import sys
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from psf_baseline import fit, METHODS, Rejected
from psf_baseline.detector import detector
from psf_baseline.inverse import _basis


def axis_moments(area, degree):
    # Integrate the standard normal by parts and then add the uniform pixel.
    phi = exp(-32.) / sqrt(2 * pi)
    normal = [1., 0.]
    for k in range(2, degree + 1):
        normal.append(0. if k % 2 else (k - 1)*normal[k - 2] -
                      2 * 8.**(k - 1) * phi / erf(8 / sqrt(2)))
    b = .45 if area else 0.
    return [sum(comb(k, j) * .75**j * normal[j] * b**(k-j) / (k-j+1)
                for j in range(k + 1) if (k-j) % 2 == 0) for k in range(degree + 1)]


def affine_case(method, area):
    # The non-square grid and varying affine transform exercise row/column order.
    h = .125
    grid = h * np.stack(np.meshgrid(np.arange(-18, 19), np.arange(-19, 20)), axis=-1)
    A = np.array([[.82, -.19], [.11, 1.02]])
    dA = np.array([[.075, .23], [-.13, .22]])
    b = h * np.array([.14, -.17])
    v = np.array([.4, -.21])
    q = h * np.array([.19, .48])
    out = fit(grid @ A.T + b, grid @ dA.T + v, q, h, method=method, area=area)
    direction = np.array([.61, -.38])
    # L = .37 + direction . inv(A) . (q - b + h * detector_offset)
    # The requested brightness is L^n. Its expectation is a finite polynomial.
    beta = np.linalg.solve(A.T, direction)
    dbeta = -np.linalg.solve(A.T, dA.T @ beta)
    c0 = .37 + beta @ (q-b)
    dc0 = dbeta @ (q-b) - beta @ v
    terms = np.r_[c0, h*beta]
    dterms = np.r_[dc0, h*dbeta]
    degree = 2 if method == "inv_cubic4" else 9
    moment = axis_moments(area, degree)
    errors = []
    for n in range(degree + 1):
        exact = np.zeros(2)
        for i in range(n+1):
            for j in range(n-i+1):
                powers = np.array([n-i-j, i, j])
                scale = comb(n, i) * comb(n-i, j) * moment[i] * moment[j]
                val = scale * np.prod(terms**powers)
                exact += [val, val * (powers @ (dterms / terms))]
        errors.append(np.abs(np.array(out.apply((.37 + grid @ direction)**n)) - exact))
    return np.max(errors, axis=0)


@pytest.mark.parametrize("area", (False, True))
def test_detector_moments(area):
    xy, w, lost = detector(area)
    moments = axis_moments(area, 12)
    assert lost < 1.e-16 and abs(sum(w) - 1.) < 1.e-13
    for n, truth in enumerate(moments):
        assert max(abs(w @ (xy**n) - truth)) < 2.e-10 * max(abs(truth), 1.)
    assert abs(w @ (xy[:, 0]**2 * xy[:, 1]**2) - moments[2]**2) < 1.e-12


@pytest.mark.parametrize("method,area", product(METHODS, [False, True]))
def test_affine(method, area):
    assert max(affine_case(method, area)) < 1.e-9


@pytest.mark.parametrize("method", METHODS)
def test_at_knots(method):
    x = np.arange(19.)
    y, dy = _basis(x, len(x), method)
    np.testing.assert_allclose(y, np.eye(len(x)), atol=1.e-12)
    np.testing.assert_allclose(dy @ (x**2), 2*x, atol=1.e-10)
    u = np.arange(1., 18.)
    left = _basis(u - 1.e-8, len(x), method)[1]
    right = _basis(u + 1.e-8, len(x), method)[1]
    assert np.max(abs(left - right)) < 1.e-5


@pytest.mark.parametrize("method", METHODS)
def test_rejection(method):
    g = np.stack(np.meshgrid(np.arange(-12, 13), np.arange(-12, 13)), axis=-1)
    for p, q, h in [(g, [0., 0.], 0.), (g*0., [0., 0.], 1.),
                    (g, [11., .5], 1.), (g, [np.nan, .2], 1.),
                    (g * [1., 1.e-11], [.1, .2], 1.)]:
        with pytest.raises(Rejected):
            fit(p, g*0., q, h, area=False, method=method)


@pytest.mark.parametrize("method", METHODS)
def test_fixed_screen_direction(method):
    g = np.stack(np.meshgrid(np.arange(-18, 19), np.arange(-18, 19)), axis=-1)
    u, v = g[..., 0], g[..., 1]
    p = np.stack([u + .005 * v**2, .82 * v - .003 * u*v], axis=-1)
    dp = np.stack([np.sin(.35*u + .2*v), .15 + .012*u**2], axis=-1)
    q = np.array([.21, -.37])
    def pair(t):
        k = fit(p+t*dp, dp, q, 1., area=True, method=method)
        result = np.zeros((2,) + g.shape[:2])
        result[:, k.index[0], k.index[1]] = np.stack([k.w, k.dw])
        return result
    eps = 1.e-5
    fd = (pair(eps)[0] - pair(-eps)[0]) / (2*eps)
    assert np.abs(fd - pair(0.)[1]).sum() < 1.e-6
