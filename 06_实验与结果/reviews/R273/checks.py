"""No scene or truth required. Invariants and small geometric counterexamples."""
import numpy as np

import upstream as alg


def check_projection():
    rng = np.random.default_rng(273)
    cam = alg.Camera()
    h, w = 5, 25
    v, u = np.indices((h, w))
    reference = rng.random((h, w))
    costs = .024 * rng.random((h, w, len(alg.D)))
    modes = alg.modes_from(costs, 2)
    cloud = alg.lift(modes, reference, cam)
    assert (np.linalg.eigvalsh(cloud.cov) > 0).all()
    assert np.allclose(modes.mass.sum(-1), 1.)
    assert np.all(np.abs(np.diff(modes.disparity, axis=2)) >= 1.5)
    assert np.allclose(cloud.xyz[..., 2], 14.4 / modes.disparity)
    maxerr = 0.
    for s in alg.SIDES:
        us, vs, d, Q = alg.project(cloud, cam, s)
        np.testing.assert_allclose(us, u[..., None] + s * modes.disparity, atol=1e-13)
        np.testing.assert_allclose(vs, np.broadcast_to(v[..., None], vs.shape), atol=1e-13)
        np.testing.assert_allclose(d, modes.disparity, atol=1e-13)
        assert (np.linalg.eigvalsh(Q) > 0).all()
        np.testing.assert_allclose(Q[..., 1, 1], alg.SIGMA**2)
        np.testing.assert_allclose(Q[..., 0, 1], 0., atol=1e-13)
        np.testing.assert_allclose(Q[..., 2, 1], 0., atol=1e-13)
        for x, y in zip(alg.features(modes, cam, s), alg.features(cloud, cam, s), strict=True):
            np.testing.assert_allclose(x, y, rtol=0., atol=1e-13)
        a = alg.transmittance(cloud, cam, s, "gauss")
        b = alg.transmittance(modes, cam, s, "gauss")
        maxerr = max(maxerr, float(np.max(np.abs(a - b))))
        assert np.all((a >= 0) & (a <= 1))
    assert maxerr < 1e-12
    print("max |T metric - T direct|", maxerr)


def check_order():
    # For candidate d=3, at u=8 the foreground d=7 at u=8-4*s
    # projects exactly on top of the query. Coincident modes are exclusive.
    cam = alg.Camera()
    j = np.flatnonzero(alg.D == 3.)[0]
    for s in alg.SIDES:
        for method in ("gauss", "box", "tent"):
            d = np.full((3, 17, 2), 7.)
            m = alg.Modes(d, np.full_like(d, .15), np.zeros_like(d))
            m.mass[1, 8] = .5
            T = alg.transmittance(m, cam, s, method)
            assert np.all(T[1, 8] == 1.)
            m.mass[1, 8-4*s] = .5
            T = alg.transmittance(m, cam, s, method)
            assert abs(T[1, 8, j] - .05) < 1e-12
            m.mass[1, 8-4*s] = (1., 0.)
            np.testing.assert_allclose(T, alg.transmittance(m, cam, s, method))
    for t in np.linspace(-3, 3, 17):
        assert np.isclose(alg.tent_cdf(t) + alg.tent_cdf(-t), 1.)
    assert alg.reweight(np.zeros(2), np.zeros(2)) > alg.reweight(np.zeros(2), np.ones(2))


def check_ambiguity():
    # Rectified fB=14.4. Squares in center-image coordinates, d offset
    # by +2 from the analytic construction. No zero-width contact needed.
    # dS in {3,4}, dA=10,dB=6.5, d_background=2.5.
    for sign in (-1, 1):
        a, b = sign * 3, sign * 3
        assert abs(a) - 1.5 > .5
        assert abs(a - b) + 1.25 < 1.5
        for ds in (3., 4.):
            side_b, side_s = b - sign * 6.5, -sign * ds
            assert abs(side_b - side_s) + .5 < 1.25
            for x in (-3., 3.):
                assert abs(x - sign * 10. - side_s) > 1.5 + .5
    # Depth moments alone are not sufficient to evaluate projected coverage.
    for d, p, expected in (([2, 6], [.5, .5], 0.), ([1, 4, 7], [2/9, 5/9, 2/9], 5/9)):
        d, p = np.asarray(d) + 2, np.asarray(p)
        assert np.isclose(d @ p, 6.)
        assert np.isclose((d - 6.)**2 @ p, 4.)
        assert np.isclose(np.maximum(1. - abs(d - 6.), 0.) @ p, expected)


def check_pipeline():
    rng = np.random.default_rng(14)
    ref = rng.random((56, 104))
    images = np.stack([ref, np.roll(ref, 5, 1), np.roll(ref, -5, 1)])
    # Repeated edge samples in this artificial check are outside the scored crop.
    sol = alg.reconstruct(images)
    fast = alg.reconstruct(images, direct=True)
    np.testing.assert_array_equal(sol["disparity"], fast["disparity"])
    np.testing.assert_allclose(sol["transmission"], fast["transmission"], atol=1e-12)
    assert np.all(sol["disparity"][4:52, 18:86] == 5.)
    assert np.all(sol["cloud"].radiance == ref)
    assert np.linalg.eigvalsh(sol["cloud"].cov).min() > 0.
    print("known 5 px shift, direct equivalence, SPD, visibility and ambiguity OK")


if __name__ == "__main__":
    check_projection()
    check_order()
    check_ambiguity()
    check_pipeline()
