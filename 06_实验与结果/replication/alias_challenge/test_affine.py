"""Independent known-value checks, no calls to the experimental renderer."""
import numpy as np

from affine import Camera, DESIGN, bundles, detector
from kernels import core
from search import axes, gate, ranked


def test_design_and_grids():
    assert len(DESIGN) == 180
    assert sorted(i for _, _, ids in bundles() for i in ids) == list(range(180))
    assert (len(axes(False)[0]), len(axes(False)[1])) == (129, 25)
    assert (len(axes(True)[0]), len(axes(True)[1])) == (257, 49)


def test_integrated_plane_and_projection():
    cam = Camera(np.eye(2), 0.25, np.array([4., 3.]), (7, 9))
    wave = (np.array([[0.125, 0.25]]), np.array([1.]), np.zeros(1))
    pixels = detector(cam, wave, 4., np.array([0., 0.]), 1., 0.)
    assert cam.project((0., 0.), 4.) == (5., 3.)
    # The right image's positive extra line places the cosine center at (5,4).
    assert abs(pixels[4, 5]-np.sinc(0.125)*np.sinc(0.25)) < 1.e-12
    assert abs(pixels[5, 5]) < 1.e-12
    # Integer cycles/pixel vanish after integration, even after a phase shift.
    wave = (np.array([[1., 0.]]), np.array([1.]), np.array([0.1]))
    assert np.abs(detector(cam, wave, 0., np.zeros(2), 0., 0.)).max() < 1.e-12


def test_numerical_kernels_agree():
    cam = Camera(np.eye(2), 0.25, np.array([30., 30.]), (61, 61))
    data = np.arange(61*61, dtype=np.float32).reshape(61, 61)
    layer = core.Strip(np.sin(data*0.273)+np.cos(data*0.135), 0)
    hh, bb = np.arange(-8., 9., 4.), np.arange(-2., 3.)
    args = ((cam, cam), (layer, layer), hh, bb)
    c = core.cube(*args, pitch=2., half=5)
    s = core.evidence(*args, pitch=2., half=5)
    np.testing.assert_allclose(c, s[0], atol=1.e-7)
    np.testing.assert_allclose(core.reduce(s, "balanced")[:, 2], 1., atol=1.e-6)


def test_refined_suppression_and_rejection():
    points = [(10., 0., .8), (11., .1, .79), (150., 0., .6)]
    assert gate(points) == "ambiguous"
    assert gate(ranked(points, True)) == "ok"
    assert gate([(970., 1., .9)]) == "height_limit"
    assert gate([(30., -36., .9)]) == "line_limit"
    assert gate([(0., 0., .31)]) == "weak"
    assert gate([]) == "empty"
