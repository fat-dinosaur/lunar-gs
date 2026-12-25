import numpy as np
import pytest

from lunargs.scene import Patch, grid, sun
from lunargs.oracle import binary_error, separation
from lunargs.records import config, check_roles, close_tree


@pytest.fixture
def patch():
    return Patch.make(config("E000"), 3, 8)


def test_impostor_and_phase(patch):
    np.testing.assert_allclose(patch.render("M",0),patch.render("P",0),atol=1.e-13)
    # A single-pixel cutoff has no detector interpretation. Check the
    # signed geometry through the change in the full image pair instead.
    gap = [np.linalg.norm(patch.render("M",a)-patch.render("P",a)) for a in (0,5,15)]
    assert gap[0] < 1.e-12 < gap[1] < gap[2]
    # M stays the very same albedo when a new light is switched on.
    new_light = sun(42, 153)
    assert np.max(np.abs(patch.render("M",0,new_light)-patch.render("P",0,new_light))) > 0.10
    np.testing.assert_array_equal(patch.render("M",0,new_light), patch.render("M",0))
    assert patch.measure(patch.ground("F")) == 0
    assert 0.8 < patch.measure(patch.ground()) < 1.25


@pytest.mark.parametrize("a", [-16., -3., 0., 11., 32.])
def test_signed_camera(patch, a):
    u, y = grid(patch.n, patch.gsd)
    x = patch.intersect("P", u, y, a)
    h, gx, gy = patch.relief(x,y)
    c, s = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
    np.testing.assert_allclose(x*c-h*s, u, atol=1e-9)
    eps = 1.e-6
    approx = (patch.relief(x+eps,y)[0]-patch.relief(x-eps,y)[0]) / (2*eps)
    np.testing.assert_allclose(gx, approx, atol=1.e-7)
    assert np.min(c-s*gx)>0


def test_binary_risk_and_noise(patch):
    # Independent check in full pixel space, no 1-D sufficient statistic.
    a = patch.render("P", 1.0)[22:42,22:42]
    b = patch.render("M", 1.0)[22:42,22:42]
    sigma = 0.015
    rng = np.random.default_rng(420)
    false = 0
    for i in range(20):
        clean = b if i%2 else a
        x = clean + rng.normal(0, sigma, (300,*a.shape))
        pred = np.sum((x-b)**2, axis=(1,2)) < np.sum((x-a)**2,axis=(1,2))
        false += np.sum(pred != (i%2))
    assert abs(false/6000 - binary_error(separation(a,b,sigma))) < 0.025
    assert binary_error(0.0) == 0.5
    with pytest.raises(ValueError):
        separation(a, b, -1.)


def test_split_and_evidence_checks():
    check_roles({"control":["L1"], "evaluation":["L2"]})
    with pytest.raises(ValueError):
        check_roles({"evaluation":["L2"],"control":["l2"]})
    with pytest.raises(ValueError):
        check_roles({"evaluation":[]})
    with pytest.raises(ValueError):
        close_tree({"depth": 2.5}, {"depth": 2.6})
    with pytest.raises(ValueError):
        check_roles({"development":["texture-17"],"evaluation":["texture-017"]})
    with pytest.raises(ValueError):
        close_tree({"median_error":1.12e-61},{"median_error":0.0})


def test_sparse_support(patch):
    h = patch.ground()
    h[patch.regions()[1]] = np.nan
    assert np.isnan(patch.measure(h))
