"""Independent analytic image generator, without any E001 evaluation texture."""
import inspect

import numpy as np
import pytest

from lunargs.matching import _minimum, _slope_correction, estimate


def plane(angles, z=0.375, gsd=0.5):
    y, u = np.indices((32, 53))
    a = np.deg2rad(angles)[:, None, None]
    x = (u - 26 + np.sin(a)*z/gsd) / np.cos(a)
    return (np.sin(0.71*x+0.29*y) + 0.7*np.cos(0.93*x-0.17*y)
            + 0.8*np.cos(0.33*x+0.65*y))


def test_public_inputs_only():
    assert tuple(inspect.signature(estimate).parameters) == (
        "images", "angles_deg", "gsd_m", "min_m", "max_m", "step_m")


@pytest.mark.parametrize("angles,z", [
    ([-16, 16], -1.345), ([0, 20], 0.375), ([-12, 4, 18], 1.654),
    ([-4, 4], -0.375)])
def test_signed_projection_and_fractional_height(angles, z):
    frames = plane(angles, z)
    result = estimate(frames, angles, 0.5)
    assert all(x.shape == frames.shape[1:] for x in result.values())
    heights = result["height_m"][5:-5, 8:-8]
    assert np.abs(heights - z).mean() < 0.055
    assert abs(heights.mean() - z) < 0.012
    assert result["valid"].dtype == result["saturated"].dtype == np.dtype(bool)
    assert np.array_equal(result["valid"], np.isfinite(result["height_m"]))
    assert np.all((result["confidence"] >= 0) & (result["confidence"] <= 1))


def test_radiometry_permutation_and_units():
    angles = [-16, -4, 8, 16]
    original = plane(angles)
    frames = original.copy()
    frames[1] = frames[1]*3.0 + 1.8
    frames[2] = frames[2]*0.7 - 1.1
    first = estimate(original, angles, 0.5)
    second = estimate(frames[::-1], angles[::-1], 1.0,
                      min_m=-6, max_m=6, step_m=0.2)
    np.testing.assert_allclose(2*first["height_m"], second["height_m"], atol=1.e-9)
    np.testing.assert_allclose(first["confidence"], second["confidence"], atol=1.e-9)


def test_no_evidence():
    frames = plane([-12, 12])
    for data, angles in [(frames, [10, 10]), (np.ones_like(frames), [-12, 12]),
                         (np.full_like(frames, np.nan), [-12, 12]),
                         (frames[:, :, :1].repeat(53, axis=2), [-12, 12])]:
        got = estimate(data, angles, 0.5)
        assert not got["valid"].any()
        assert np.isnan(got["height_m"]).all()
        assert not got["confidence"].any()
        assert not got["saturated"].any()


def test_gaps_and_no_sensor_extrapolation():
    frames = plane([-16, 16])
    frames[1, 14, 23] = np.nan
    result = estimate(frames, [-16, 16], 0.5)
    assert not result["valid"][:, [0, -1]].any()
    assert not result["valid"][12:17, 21:25].any()
    assert result["valid"][6:26, 33:43].all()
    assert not result["confidence"][~result["valid"]].any()


def test_no_high_confidence_at_search_bound():
    frames = plane([-4, 4], z=1.8)
    got = estimate(frames, [-4, 4], 0.5, min_m=-0.5, max_m=1.0, step_m=0.1)
    assert got["saturated"][6:-6, 7:-7].mean() > 0.95
    assert np.all(got["confidence"][got["saturated"]] == 0)


def test_subpixel_minimum_and_neumann_correction():
    levels = np.linspace(-1, 1, 21)
    target = np.array([[-1.1, -0.237], [0.341, 1.2]])
    cost = (levels[:, None, None]-target)**2
    np.testing.assert_allclose(_minimum(cost, levels), np.clip(target, -1, 1))
    assert abs(_slope_correction(target).sum()) < 1.e-12
    assert not _slope_correction(np.ones((3, 4))).any()


@pytest.mark.parametrize("args,params", [
    (([0], 1), {}), (([-90, 0], 1), {}), (([0, np.nan], 1), {}),
    (([-10, 10], 0), {}), (([-10, 10], 1), {"step_m": -1}),
    (([-10, 10], 1), {"step_m": 0.7}), (([-10, 10], 1), {"step_m": 6}),
    (([-10, 10], 1), {"min_m": 3}), (([-10, 10], np.inf), {})])
def test_invalid_inputs(args, params):
    with pytest.raises(ValueError):
        estimate(plane([-10, 10]), *args, **params)
