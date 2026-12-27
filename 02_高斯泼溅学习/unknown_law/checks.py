"""Single-process A-only fixtures; no labels are inputs to the estimator."""
from dataclasses import fields, replace
from inspect import signature
from develop import (compile_grid, generate, mixed, vectors, simulate_a, truth, LAWS,
                     estimate, prepare, suite, np)
from unknown_law import profile, ratios, solve, center
from unknown_law.geometry import DEPTH
from pit_forward.geometry import _beam, _hit
from pit_forward.model import texture, profile as height, reflectance

close = np.testing.assert_allclose


def isolation(anchor, grid):
    poison = replace(anchor, law="forbidden", noise=-1., sub=-9)
    rebuild = compile_grid(poison)
    assert tuple(signature(estimate).parameters) == ("images", "geometry")
    for v, w in zip((grid.rc, grid.slopes), (rebuild.rc, rebuild.slopes), strict=True):
        np.testing.assert_array_equal(v, w)
    sun, obs = vectors(anchor)
    z = prepare(grid, suns=sun, observers=obs)
    assert {f.name for f in fields(z)} == {"rc", "lambert", "law_axis", "sums"}
    assert all(type(a) is np.ndarray and a.flags.owndata and not a.flags.writeable and
               a.dtype == np.float64 for a in (z.rc, z.lambert, z.law_axis, z.sums))
    y = anchor.images
    p, loss = solve(ratios(y, z), z)
    other = simulate_a(0, "F", law="lambert", noise=.002)
    estimate(other.images, z)
    again = prepare(rebuild, suns=vectors(poison)[0], observers=vectors(poison)[1])
    p1, loss1 = solve(ratios(poison.images, again), again)
    assert p == p1 and loss.tobytes() == loss1.tobytes()
    # Interpolation is linear. Scaling the whole readout must leave the depth profile fixed.
    y2 = y.copy()
    y2[1] *= 1.25
    p2, loss2 = solve(ratios(y2, z), z)
    close(loss, loss2, rtol=1.e-10, atol=1.e-16)
    close([p2.depth_m, p2.exponent, p2.gain_ratio],
          [p.depth_m, p.exponent, 1.25*p.gain_ratio], atol=2.e-10, rtol=0.)
    for bad in (poison, y[:, :-1], np.zeros_like(y), y.astype(np.float32)):
        try:
            estimate(bad, z)
        except ValueError:
            continue
        raise AssertionError("unsafe input accepted")
    return z


def regression(z):
    # Prescribed subfamily on the ground, independent of camera interpolation.
    y = z.lambert+.37*z.law_axis+np.log(1.23)
    r, t = profile(y, z)
    mid = int(np.flatnonzero(DEPTH == 0.)[0])
    close(np.delete(t, mid), .37, rtol=0., atol=2.e-12)
    close(center(r), 0., atol=1.e-13)
    assert t[mid] == 0. and np.std(z.law_axis[mid]) < 1.e-14
    y = y.copy()
    y[np.arange(len(y)) != mid] += .04*np.sin(np.arange(y.shape[1]))
    flat, _ = solve(y, z)
    assert flat.index == mid and flat.exponent is None and flat.gain_ratio is None
    for t0, t1 in ((-.3, 0.), (1.4, 1.)):
        _, values = profile(z.lambert+t0*z.law_axis+.042, z)
        close(np.delete(values, mid), t1, atol=1.e-12)
    # Swap sun and observer. Their sums coincide for every normal.
    directions = np.array([[0., 0., 1.], [.6, 0., .8]])
    from unknown_law import Layout
    artificial = np.stack((np.sin(z.lambert), np.cos(z.lambert)))*.1
    exchanged = prepare(Layout(z.rc, artificial), suns=directions, observers=directions[::-1])
    assert np.all(exchanged.law_axis == 0.)


def hybrid_reference(rotate):
    # Rebuild direct M subpixel material on A only, separate from the solver.
    g = 0
    pair = simulate_a(g, "M", rotate=rotate)
    sun, obs = vectors(pair)
    alt = simulate_a(g, "M", law="ls", rotate=rotate)
    expected = mixed(pair.images, alt.images, sun, obs, "M")
    direct = []
    def refl(p, q, i):
        return sum(.5*reflectance(p, q, sun[i], obs[i], law) for law in LAWS[:2])
    crater = truth(g, "P")
    for i in range(2):
        q = _hit(_beam("A", i, 2), 0., truth(g, "M"))
        _, dx, dy = height(q.x, q.y, crater.depth, crater.shape)
        material = .4*texture(g, q.x, q.y)*refl(dx, dy, 0)/refl(0., 0., 0)
        assert np.min(material) > 0 and np.max(material) < 1
        direct.append((material*refl(0., 0., i)).mean(axis=(-1, -2)))
    close(expected, np.stack(direct), rtol=0., atol=3.e-16)


def exposure(anchor, grid):
    imgs = {}
    for law, sigma, gain, image, sun, obs in generate(0, False, "P", anchor):
        imgs[law, sigma, gain] = image
    for law in LAWS:
        delta = imgs[law, .002, 1.]-imgs[law, 0., 1.]
        for gain in (.8, 1.25):
            close(imgs[law, .002, gain]-imgs[law, 0., gain], delta, atol=2.e-16, rtol=0.)
            assert abs(imgs[law, .002, gain][1]-gain*imgs[law, .002, 1.][1]).max() > 1.e-5
    # Independent two-column least squares check at a nonzero candidate.
    z = prepare(grid, suns=sun, observers=obs)
    y = ratios(imgs["mix", .002, 1.], z)
    residual, exponent = profile(y, z)
    for k in range(len(DEPTH)):
        if DEPTH[k] == 0:
            continue
        d = np.column_stack([np.ones(y.shape[1]), z.law_axis[k]])
        b = y[k]-z.lambert[k]
        fit = np.linalg.lstsq(d, b, rcond=None)[0]
        t = np.clip(fit[1], 0., 1.)
        close(exponent[k], t, atol=2.e-12, rtol=0.)
        r = b-d[:, 1]*t
        close(center(residual)[k], r-r.mean(), atol=1.e-13)
    full = suite(imgs["mix", .002, 1.], z)[0]
    assert full["profile"] == estimate(imgs["mix", .002, 1.], z)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    sample = simulate_a(0, "P", law="ls", noise=.002)
    grid = compile_grid(sample)
    regression(isolation(sample, grid))
    for rot in (False, True):
        hybrid_reference(rot)
    exposure(sample, grid)
    print("A-only isolation, profile, flat rank, swapped directions, mixture and exposure passed")
