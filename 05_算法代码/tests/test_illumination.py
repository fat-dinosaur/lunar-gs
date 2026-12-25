"""Analytic geometry and derivative checks only. No synthetic terrain imports."""
import numpy as np
import pytest

from lunargs import illumination as il
from lunargs import matching


def _plane(gsd=0.50, z=0.40, azimuth=70.):
    y, col = np.indices((24, 39))
    angles = np.array([-16., 16.])
    a = np.deg2rad(angles)[:, None, None]
    x = (col - 19 + np.sin(a)*z/gsd) / np.cos(a)
    gray = 0.3 + 0.06*np.sin(0.65*x+0.25*y) + 0.04*np.cos(0.44*x-0.18*y)
    el = np.deg2rad([58., 53.])
    az = np.deg2rad([0., azimuth])
    sun = np.column_stack((np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)))
    return gray*sun[:, 2, None, None], angles, gsd, sun


def test_flat_metric_scale_and_reordering():
    data, angles, gsd, sun = _plane()
    result = il.estimate(data, angles, gsd, sun)
    assert result["mode"] == "illumination"
    assert np.nanmedian(np.abs(result["height_m"]-0.4)) < 0.05
    flipped = il.estimate(data[::-1], angles[::-1], 2*gsd,
                          2*sun[::-1], max_abs_m=6., increment_m=0.20)
    np.testing.assert_allclose(flipped["height_m"], 2*result["height_m"], atol=1.e-5)
    assert np.array_equal(result["valid"], np.isfinite(result["height_m"]))
    assert np.all((result["confidence"] >= 0.) & (result["confidence"] <= 1.))


@pytest.mark.parametrize("coupled", [True, False])
def test_forward_loss_directional_derivative(coupled):
    data, angles, gsd, sun = _plane()
    prob = il._Problem(data, np.deg2rad(angles), sun, 3./gsd, 1., coupled)
    y, x = np.indices(data.shape[1:])
    theta = prob.initial(0.7 + 0.12*np.sin(0.7*x+0.5*y))
    loss, grad = prob.objective(theta)
    assert np.isfinite(loss)
    for k in (0, 1):
        direction = np.zeros_like(theta)
        direction.reshape(2, -1)[k] = np.cos(0.45*x+0.89*y).ravel()
        eps = 1.e-6
        left = prob.objective(theta - eps*direction)[0]
        right = prob.objective(theta + eps*direction)[0]
        np.testing.assert_allclose((right-left)/(2*eps), direction @ grad,
                                   rtol=1.e-5, atol=1.e-6)


def test_constant_projected_radiance():
    y, x = np.indices((11, 31))
    col = 1. + 0.9*x + 0.15*np.sin(x-y)
    jac = 0.9 + 0.15*np.cos(x-y)
    loss, *_ = il._sensor(np.full_like(col, 0.7), np.abs(x-15) <= 10, col, jac,
                          np.full_like(col, 0.7))
    assert loss < 1.e-8


@pytest.mark.parametrize("case", ["static", "missing", "oblique", "clipped"])
def test_exact_stereo_fallback(case):
    data, angles, gsd, sun = _plane()
    if case == "static":
        sun[:] = sun[0]
    if case == "missing":
        data[0, 10, 12] = np.nan
    if case == "oblique":
        sun[0] = (1., 0., 0.1)
    if case == "clipped":
        data[0, 8, 12] = 0.
    result = il.estimate(data, angles, gsd, sun, max_abs_m=12., increment_m=0.10)
    expected = matching.estimate(data, angles, gsd, min_m=-12., max_m=12., step_m=0.10)
    assert result["mode"] == "matching_"+case
    for key in expected:
        np.testing.assert_array_equal(result[key], expected[key])


def test_invalid_geometry_and_inputs():
    data, angles, gsd, sun = _plane()
    for bad in (None, sun[:1], np.zeros_like(sun), -sun, sun*np.nan, np.ma.array(sun)):
        with pytest.raises(ValueError):
            il.estimate(data, angles, gsd, bad)
    for invalid in (-data, data*10, np.ma.array(data)):
        with pytest.raises(ValueError):
            il.estimate(invalid, angles, gsd, sun)
    for increment in (0., True, 0.7):
        with pytest.raises(ValueError):
            il.estimate(data, angles, gsd, sun, increment_m=increment)
    result = il.estimate(data, [2., 2.], gsd, sun)
    assert result["mode"] == "matching_unsupported" and not result["valid"].any()


def test_three_views_extended_search_on_rectangular_patch():
    y, u = np.indices((24, 61))
    angles, gsd, z = np.array([-15., 0., 12.]), 0.5, -0.3
    a = np.deg2rad(angles)[:, None, None]
    x = (u - 30 + np.sin(a)*z/gsd) / np.cos(a)
    texture = 0.35 + 0.07*np.sin(0.31*x-0.4*y) + 0.05*np.cos(0.62*x+0.1*y)
    sun = np.array([[0.6, 0., 0.8], [0., -0.6, 0.8], [0., 0.6, 0.8]])
    data = texture*sun[:, 2, None, None]
    result = il.estimate(data, angles, gsd, sun, max_abs_m=12., increment_m=0.10)
    assert result["mode"] == "illumination"
    assert np.nanmedian(np.abs(result["height_m"]-z)) < 0.06
