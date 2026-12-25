"""E003 generator checks. Only the designated development worlds 3 and 9."""
import numpy as np
import pytest

from lunargs.terrain import DESIGN_SUN_DEG, MAX_SLOPE, Sensor, Terrain


def axes(t):
    row, col = np.indices((t.n, t.n))
    origin = (t.n - 1)/2
    return (col - origin)*t.gsd, (row - origin)*t.gsd


@pytest.mark.parametrize("seed", [3, 9])
@pytest.mark.parametrize("diameter", [8., 12.])
def test_counterfactual_geometry_and_signed_measure(seed, diameter):
    t = Terrain.make(seed, diameter)
    x, y = axes(t)
    p, m, f = (t.ground(k) for k in "PMF")
    np.testing.assert_array_equal(p, t.background + t.crater)
    np.testing.assert_array_equal(m, f)
    np.testing.assert_array_equal(m, t.background)
    assert np.std(m) > .01
    assert np.min(t.crater) < -.06*diameter and np.max(t.crater) > .02
    r = np.hypot(x - t.center[0], y - t.center[1])/t.radius
    assert np.all(t.crater[r > 1.65] == 0)
    np.testing.assert_allclose((np.array(t.center_rc[::-1]) - 31.5)*t.gsd, t.center)
    rim, floor = t.regions()
    np.testing.assert_array_equal(rim, (r >= .86) & (r <= 1.1))
    np.testing.assert_array_equal(floor, r <= .25)
    assert floor.sum() >= 9 and rim.sum() >= 24
    assert t.measure(m) == np.median(m[rim]) - np.median(m[floor])
    assert t.measure(p) - t.measure(m) > .05*diameter
    # Neither a zero negative reference nor taking medians after subtraction
    # would be valid on these four development scenes.
    assert abs(t.measure(m)) > 1.e-3
    assert abs(t.measure(p) - t.measure(m) - t.measure(p - m)) > 1.e-4
    assert t.measure(-p) == -t.measure(p)
    p[floor] = np.nan
    assert np.isnan(t.measure(p))
    assert np.isfinite(t.ground()).all()


@pytest.mark.parametrize("seed", [3, 9])
def test_asymmetry_and_continuous_gradients(seed):
    t = Terrain.make(seed)
    cx, cy = t.center
    angle = np.linspace(0, 2*np.pi, 64, endpoint=False)
    dx, dy = t.radius*np.cos(angle), t.radius*np.sin(angle)

    def injection(x, y):
        return t.surface("P", x, y)[0] - t.surface("M", x, y)[0]

    assert np.ptp(injection(cx + dx, cy + dy) - injection(cx - dx, cy - dy)) > .02
    _, px, py = t.surface("P", cx, cy)
    _, bx, by = t.surface("M", cx, cy)
    assert px == bx and py == by  # no singularity at the center

    x = np.linspace(-16., 16., 3200)
    y = cy + np.cos(x)
    step = 1.e-6
    for kind in ("P", "F"):
        _, gx, gy = t.surface(kind, x, y)
        assert np.max(np.hypot(gx, gy)) < MAX_SLOPE
        for u, v, analytic in [(step, 0., gx), (0., step, gy)]:
            finite = (t.surface(kind, x+u, y+v)[0] - t.surface(kind, x-u, y-v)[0])/(2*step)
            np.testing.assert_allclose(finite, analytic, rtol=0, atol=1.e-8)


def test_signed_projection_and_unique_hit():
    t = Terrain.make(9, 12.)
    u = np.linspace(-17, 17, 513)
    y = t.center[1]
    for kind in "PMF":
        for angle in (-30, -16, 0, 16, 30):
            x = t.intersect(kind, u, y, angle)
            assert np.all(np.diff(x) > 0)
            z, gx, _ = t.surface(kind, x, y)
            c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            assert np.min(c - s*gx) > .43
            np.testing.assert_allclose(x*c - z*s, u, atol=1.1e-11, rtol=0)
            if kind == "P" and angle:
                assert np.max(np.abs(x*c + z*s - u)) > .1  # wrong height sign


@pytest.mark.parametrize("seed", [3, 9])
def test_identical_nadir_and_nonidentical_oblique(seed):
    t = Terrain.make(seed)
    (p, pn), (m, mn), (f, fn) = [
        t.observe(k, [0, -16, 16], noise_seed=seed) for k in "PMF"]
    for clean, noisy in [(p, pn), (m, mn), (f, fn)]:
        assert clean.shape == noisy.shape == (3, 64, 64)
        assert clean.dtype == noisy.dtype == np.float64
        assert not np.shares_memory(clean, noisy)
        assert 0 < noisy.min() < noisy.max() < 1
        np.testing.assert_allclose(noisy - clean, pn - p, rtol=0, atol=1.e-15)
    np.testing.assert_array_equal(p[0], m[0])
    np.testing.assert_array_equal(pn[0], mn[0])
    assert np.max(abs(m[0] - f[0])) > .01
    assert np.all(np.max(abs(p[1:] - m[1:]), axis=(1, 2)) > 1.e-3)
    assert .014 < (pn - p).std() < .016


def test_fixed_albedo_and_relighting_from_independent_cosines():
    t = Terrain.make(3)
    x, y = axes(t)
    a = {k: t.albedo(k, x, y) for k in "PMF"}
    assert np.all((a["M"] > 0.) & (a["M"] < 1.))
    np.testing.assert_array_equal(a["P"], a["F"])
    assert np.max(abs(a["M"] - a["F"])) > .02
    sensor = Sensor(1, 0., 0.)
    offsets = [(0., 0.), (-8., 40.), (38., 0.)]
    images = {}
    for kind in "PMF":
        images[kind], noisy = t.observe(kind, [0]*3, sensor=sensor, sun_offsets_deg=offsets)
        np.testing.assert_array_equal(noisy, images[kind])
        assert not np.shares_memory(noisy, images[kind])
        _, gx, gy = t.surface(kind, x, y)
        for i, offset in enumerate(offsets):
            e, az = np.deg2rad(np.add(DESIGN_SUN_DEG, offset))
            mu = (np.sin(e) - np.cos(e)*(gx*np.cos(az) + gy*np.sin(az)))
            mu /= np.sqrt(1 + gx**2 + gy**2)
            assert np.all(mu > 0)
            np.testing.assert_allclose(images[kind][i], a[kind]*mu, rtol=0, atol=1.e-15)
        np.testing.assert_array_equal(a[kind], t.albedo(kind, x, y))
    assert np.max(abs(images["P"][1] - images["M"][1])) > .01


def test_seed_domains_and_repeatability():
    t = Terrain.make(3)
    other = Terrain.make(9)
    same_parent = Terrain.make(3, 12.)
    x, y = axes(t)
    np.testing.assert_array_equal(t.background, same_parent.background)
    np.testing.assert_array_equal(t.albedo("P", x, y), same_parent.albedo("P", x, y))
    assert t.center == same_parent.center
    assert t.center != other.center
    assert not np.array_equal(t.background, other.background)
    assert not np.array_equal(t.crater, other.crater)
    assert not np.array_equal(t.albedo("P", x, y), other.albedo("P", x, y))
    clean, noisy = t.observe("P", [-16, 16], noise_seed=3)
    retry = Terrain.make(3).observe("P", [-16, 16])
    np.testing.assert_array_equal(retry[0], clean)
    np.testing.assert_array_equal(retry[1], noisy)
    permuted, changed = t.observe("P", [16, -16], noise_seed=9)
    np.testing.assert_array_equal(permuted[::-1], clean)
    assert not np.array_equal(changed[::-1], noisy)
    assert not np.array_equal((noisy - clean)[0], (noisy - clean)[1])


def test_detector_integration_and_development_convergence():
    t = Terrain.make(3)
    fine = Terrain.make(3, n=128, gsd_m=.25)
    raw, _ = fine.observe("P", [-16], sensor=Sensor(1, 0., 0.))
    box, _ = t.observe("P", [-16], sensor=Sensor(2, 0., 0.))
    np.testing.assert_array_equal(raw.reshape(1, 64, 2, 64, 2).mean((2, 4)), box)
    normal, _ = t.observe("P", [-16])
    refined, _ = t.observe("P", [-16], sensor=Sensor(6))
    assert np.sqrt(np.mean((normal - refined)**2)) < 2.e-4
    assert np.max(np.abs(normal - refined)) < .001


@pytest.mark.parametrize("kwargs", [
    {"seed": True}, {"seed": -1}, {"seed": 3.}, {"seed": 2**64},
    {"seed": 3, "n": 64.}, {"seed": 3, "n": 32, "diameter_m": 12.},
    {"seed": 3, "gsd_m": 0.}, {"seed": 3, "diameter_m": np.inf},
])
def test_invalid_terrain(kwargs):
    with pytest.raises(ValueError):
        Terrain.make(**kwargs)


@pytest.mark.parametrize("args", [(0,), (1.5,), (True,), (1, -1.), (2, .3, np.nan)])
def test_invalid_sensor(args):
    with pytest.raises(ValueError):
        Sensor(*args)


@pytest.mark.parametrize("angles,options", [
    ([], {}), (0, {}), ([[16]], {}), ([0, True], {}), ([np.nan], {}), ([31], {}),
    ([0], {"noise_seed": -1}), ([0], {"sensor": None}),
    ([0], {"sun_offsets_deg": [1., 1.]}), ([0], {"sun_offsets_deg": [(0., np.nan)]}),
    ([0], {"sun_offsets_deg": [(-9., 0.)]}), ([0], {"sun_offsets_deg": [(39., 1.)]}),
    ([0], {"sun_offsets_deg": [(0., -181.)]}),
])
def test_invalid_observation(angles, options):
    with pytest.raises(ValueError):
        Terrain.make(3).observe("P", angles, **options)


def test_invalid_reference():
    t = Terrain.make(9)
    with pytest.raises(ValueError):
        t.ground("mislabel")
    with pytest.raises(ValueError):
        t.surface("P", 0, np.nan)
    with pytest.raises(ValueError):
        t.measure(np.zeros((63, 64)))
    with pytest.raises(ValueError):
        t.measure(t.background, minimum=1.1)
    with pytest.raises(ValueError):
        t.measure(np.ma.masked_array(t.background))
