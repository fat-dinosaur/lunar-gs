"""Analytic tests of normalized 2D splats, no terrain or external imagery."""
import numpy as np
import pytest

from lunargs import conservative_splat as cs


def plane(height=0.3, gsd=0.5):
    y, u = np.indices((16, 29))
    angles = np.array([-16., 16.])
    a = np.deg2rad(angles)[:, None, None]
    x = (u-14+height*np.sin(a)/gsd)/np.cos(a)
    intensity = 0.35 + 0.08*np.cos(0.63*x+0.35*y) + 0.04*np.sin(0.42*x-0.6*y)
    return intensity, angles, gsd


@pytest.mark.parametrize("k", [1, 2, 3])
def test_grid(k):
    x, a, dx = cs._grid(13, k)
    np.testing.assert_allclose(a.sum(axis=1), 1., atol=1.e-13)
    np.testing.assert_allclose(dx.sum(axis=1), 0., atol=1.e-13)
    np.testing.assert_allclose(a @ np.arange(13), np.clip(x, 0., 12.), atol=1.e-13)
    slope = dx @ np.arange(13)
    np.testing.assert_allclose(slope[(x > 0) & (x < 12)], 1., atol=1.e-13)


@pytest.mark.parametrize("method,k", [("area", 1), ("area", 2), ("area", 3),
                                      ("unit", 1), ("unit", 2), ("unit", 3),
                                      ("stereo", 1)])
def test_gradient(method, k):
    images, angles, _ = plane()
    y, x = np.indices(images.shape[1:])
    problem = cs._Problem(images, angles, 6., method, k)
    z = 0.37+0.15*np.sin(0.6*x+0.7*y)
    state = problem.start(z)
    _, grad = problem.objective(state)
    for variable in (0, 1):
        v = np.zeros_like(state)
        v.reshape(2, -1)[variable] = np.cos(0.2*x-0.79*y).ravel()
        eps = 1.e-6
        diff = (problem.objective(state+eps*v)[0]-problem.objective(state-eps*v)[0])/(2*eps)
        np.testing.assert_allclose(v @ grad, diff, atol=5.e-6, rtol=1.e-5)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_constant_radiance(k):
    images, angles, _ = plane()
    y, x = np.indices(images.shape[1:])
    z = 0.47*np.cos(0.54*x+0.22*y)
    for method in ("area", "unit"):
        problem = cs._Problem(np.full_like(images, 0.4), angles, 6., method, k)
        _, sq, _, _ = problem._data(z, np.full_like(z, 0.4))
        assert sq < 1.e-20


@pytest.mark.parametrize("method", ["area", "unit", "stereo"])
def test_plane_height_and_scale(method):
    frames, angles, gsd = plane()
    result = cs.estimate(frames, angles, gsd, method=method)
    assert result["mode"] == method and not result["folds"]
    assert np.nanmedian(np.abs(result["height_m"]-0.3)) < 0.05
    assert np.array_equal(result["valid"], np.isfinite(result["height_m"]))
    assert not result["valid"][:2].any()
    assert result["observations"] > 0 and result["iterations"] <= 60
    assert not result["confidence"][~result["valid"]].any()
    scaled = cs.estimate(frames, angles, 2*gsd, max_abs_m=6., increment_m=0.2, method=method)
    np.testing.assert_allclose(scaled["height_m"], 2*result["height_m"], atol=1.e-6)


def test_inputs_and_support():
    frames, angles, gsd = plane()
    for kwargs in ({"subdivision": 0}, {"subdivision": True}, {"method": "oracle"},
                   {"max_abs_m": np.nan}, {"increment_m": 0.7}):
        with pytest.raises(ValueError):
            cs.estimate(frames, angles, gsd, **kwargs)
    for invalid in (-frames, frames*np.nan, np.ma.array(frames)):
        with pytest.raises(ValueError):
            cs.estimate(invalid, angles, gsd)
    assert not cs.estimate(frames, [0., 0.], gsd)["valid"].any()
    assert not cs.estimate(frames, angles, gsd, max_abs_m=20.)["valid"].any()
