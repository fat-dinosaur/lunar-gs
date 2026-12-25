"""Independent integral, shape derivative and identifiability checks."""
import numpy as np
import pytest
from scipy.integrate import quad

import experiment as exp
import sensor


@pytest.mark.parametrize("sigma", [0.27, 0.55, 0.85])
def test_constant_and_affine_radiance(sigma):
    x = exp.grid("irregular", 0.4)
    p = exp.PIXELS
    a = np.deg2rad(16.)
    u = np.cos(a)*x-np.sin(a)*(0.32*x+0.71*np.sin(x))
    w = sensor.weights(u, p, sigma)
    np.testing.assert_allclose(w.sum(axis=1), 1., atol=1.e-9, rtol=0)
    np.testing.assert_allclose(w @ (0.4+0.01*u), 0.4+0.01*p, atol=1.e-9, rtol=0)


@pytest.mark.parametrize("box", [True, False])
def test_moments_against_direct_quadrature(box):
    for t in (-2., -0.7, 0., 0.25, 1.4):
        f, g = sensor.moments(t, 0.55, box)
        for power, value in enumerate((f, g)):
            ref, _ = quad(lambda s: s**power*sensor.kernel(s, 0.55, box), -10., t)
            np.testing.assert_allclose(value, ref, atol=1.e-10, rtol=0)


@pytest.mark.parametrize("angle", [-16., 16.])
def test_analytic_height_jacobian_including_boundaries(angle):
    x = np.linspace(-4., 5., 17)
    p = np.linspace(-5.1, 5.8, 31)
    z, value = 0.35*np.cos(x)+0.25*x, 0.5+0.1*np.sin(2*x)
    y, jac, w = sensor.render(x, z, value, p, angle, 0.55)
    np.testing.assert_allclose(y, w @ value, atol=1.e-12)
    for delta, direction in zip(np.eye(len(x)), jac.T):
        eps = 1.e-5
        low = sensor.render(x, z-eps*delta, value, p, angle, 0.55)[0]
        high = sensor.render(x, z+eps*delta, value, p, angle, 0.55)[0]
        np.testing.assert_allclose((high-low)/(2*eps), direction, atol=1.e-6, rtol=0)


def test_fold_refused():
    with pytest.raises(ValueError):
        sensor.render([0., 1.], [0., 4.], [0.2, 0.3], [0.], 30., 0.5)


def test_point_density_equivalence_on_plane():
    x = exp.grid("irregular", 0.7)
    u = 0.65*x+0.24
    base = sensor.point_weights(x, u, exp.PIXELS, 0.55, "map")
    area = sensor.point_weights(x, u, exp.PIXELS, 0.55, "area")
    np.testing.assert_allclose(base, area, atol=1.e-12, rtol=0)


def test_ray_quadrature_convergence():
    for mode in ("plane", "wave"):
        for phase in np.arange(4)*np.pi/2:
            np.testing.assert_allclose(exp.observe(mode, phase), exp.observe(mode, phase, 224),
                                       atol=1.e-9, rtol=0)


def test_plane_unknown_texture_single_view_gauge():
    # Exact continuous sine-pair basis after optical blur and pixel integration.
    def design(a):
        frames = []
        for angle in exp.ANGLES:
            s, c = np.sin(angle), np.cos(angle)
            j = c-s*exp.SLOPE
            omega = exp.FREQ/j
            gain = np.exp(-0.5*(exp.SIGMA*omega)**2)*np.sinc(omega/(2*np.pi))
            frames.append(exp.basis((exp.PIXELS+s*a)/j)*np.r_[1., gain, gain])
        return np.vstack(frames)

    sample = design(0.3) @ np.linspace(0.03, 0.12, 9)
    monocular = exp.project(design(-0.2)[:49], sample[:49])[0]
    stereo = exp.project(design(-0.2), sample)[0]
    assert np.linalg.norm(monocular) < 1.e-10
    assert np.linalg.norm(stereo) > 0.01
