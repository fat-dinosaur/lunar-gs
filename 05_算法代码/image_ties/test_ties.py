"""API tests on analytic non-square images, no real products."""
import numpy as np
import pytest

from . import line_offset, match_pair


def _images(dx=1.3, dy=-0.38):
    y, x = np.indices((88, 104))
    def f(x, y):
        return (0.35 + 0.07*np.sin(0.79*x-0.22*y) + 0.06*np.cos(0.87*y+0.17*x)
                + 0.05*np.sin(1.22*x+0.4*y) + 0.05*np.cos(1.23*y-0.72*x))
    return f(x, y), 1.2*f(x-dx, y-dy)+0.05


def test_noninteger_initial_and_line_units():
    left, right = _images()
    centers = np.array([[40.1, 32.25], [69.8, 48.7]])
    ties = match_pair(left, right, centers_xy=centers, initial_xy=(1., -0.2),
                      line_xy=(0.15, -0.5))
    assert ties["accepted"].all()
    np.testing.assert_allclose(ties["delta_xy"], [[1.3, -0.38]]*2, atol=0.02)
    np.testing.assert_allclose(ties["line_px"], 0.36, atol=0.04)
    np.testing.assert_allclose(ties["target_xy"], centers+ties["delta_xy"])


def test_line_unobservable_does_not_invalidate_xy():
    a, b = _images()
    ties = match_pair(a, b, line_xy=(1., 0.1))
    assert ties["accepted"].any()
    assert not ties["line_available"].any()
    assert np.isnan(ties["line_px"]).all()
    assert not line_offset(ties)["accepted"]


def test_per_point_geometry_and_direction_reversal():
    a, b = _images()
    pts = np.array([[45., 50.], [53., 47.]])
    result = match_pair(a, b, centers_xy=pts, parallax_xy=((1., 0.), (-1., 0.)),
                        line_xy=((0., 1.), (0., 1.)))
    np.testing.assert_allclose(result["cross_px"], [-0.38, 0.38], atol=0.02)
    np.testing.assert_allclose(result["line_px"], -0.38, atol=0.02)


def test_missing_support_and_border():
    a, b = _images()
    a[42, 50] = np.nan
    result = match_pair(a, b, centers_xy=[[50, 42], [2, 2]])
    assert not result["accepted"].any() and np.isnan(result["target_xy"]).all()
    assert np.all(result["reason"] == "support")
    tiny = match_pair(a[:9, :9], b[:9, :9])
    assert len(tiny["accepted"]) == 0
    assert not line_offset(tiny)["accepted"]


def test_robust_line_model():
    y = np.repeat(np.arange(10., 100., 10.), 3)
    obs = 0.45+0.006*(y-50.)
    obs[[0, -1]] += [3., -4.]
    ties = dict(reference_xy=np.column_stack((y*0, y)), line_px=obs,
                confidence=np.ones_like(y), line_available=np.ones(len(y), bool))
    correction = line_offset(ties, trend=True, at_line=50.)
    assert correction["accepted"]
    assert abs(correction["slope"]-0.006) < 0.0001
    assert abs(correction["offset_px"]-0.45) < 0.002
    assert not line_offset(ties, trend=True, line_coord=y*0)["accepted"]


def test_invalid_inputs():
    a, b = _images()
    for kwargs in ({"parallax_xy": [0., 0.]}, {"search": [0, 2]},
                   {"radius": True}, {"centers_xy": [5., 6.]}, {"method": "guess"}):
        with pytest.raises(ValueError):
            match_pair(a, b, **kwargs)
    with pytest.raises(ValueError):
        match_pair(a, np.ma.array(b))
