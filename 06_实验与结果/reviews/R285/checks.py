"""Invariants independent of the six scenes, their truth and scores."""
from math import floor

import numpy as np

import stereo as alg


def check_costs(rng):
    x = rng.random((3, 6, 31))
    for swap in (0, 1, 2):
        frames = np.roll(x, swap, axis=0)
        for i, s in enumerate(alg.SIDES):
            actual = alg.pair_cost(frames[0], frames[i + 1], s)
            np.testing.assert_array_equal(alg.image_costs(frames)[i], actual)


def check_margins(rng):
    costs = rng.random((3, 35, 25)) * .23
    for sign in (-1, 1):
        v, f = alg.margins(costs, sign)
        for y, u, j in np.ndindex(costs.shape):
            d = alg.D[j]
            z = u + sign * d
            expected = np.array([0., .08])
            if 0 <= z < costs.shape[1] and z <= costs.shape[1] - 1:
                expected.fill(0.)
                for p in (floor(z), floor(z) + 1):
                    if p - z == 1.:
                        continue
                    q = costs[y, p].tolist()
                    near = min([c for k, c in zip(alg.D, q) if abs(k - d) <= .5])
                    fg = min([c for k, c in zip(alg.D, q) if k >= d + 1], default=np.inf)
                    expected += (1. - abs(p - z)) * np.minimum([near - min(q), fg - min(q)], .08)
            np.testing.assert_allclose([v[y, u, j], f[y, u, j]], expected, atol=1e-15, rtol=0.)


def check_states():
    c = np.array([[.01, .01, .1, .1], [.01, .1, .01, .1]])
    v = np.array([[0., 0., .05, .05], [0., .05, 0., .05]])
    f = np.array([[.08, .08, 0., 0.], [.08, 0., .08, 0.]])
    a, h = alg.price(c, v, f, "reverse")
    costs = alg.states(a, h)
    np.testing.assert_array_equal(costs.argmin(0), [0, 1, 2, 1])
    np.testing.assert_allclose(costs.min(0), [.01, .014, .014, .0715])
    # Uninformative reverse matches cost more to drop than clear frontal matches.
    _, h0 = alg.price(c, 0., 0., "reverse")
    assert h0 == .038


def check_shifts(rng):
    center = rng.random((56, 104))
    x = np.stack([center, np.roll(center, 5, 1), np.roll(center, -5, 1)])
    x.setflags(write=False)
    for i, s in enumerate(alg.SIDES):
        reverse = alg.pair_cost(x[i + 1], x[0], -s)
        wide = alg.pair_cost(x[i + 1], x[2 - i], -2 * s)
        for c in (reverse, wide):
            assert np.all(alg.D[c.argmin(-1)][4:52, 18:86] == 5.)
    for arm in alg.ARMS:
        d = alg.predict(x, arm)
        assert np.all(d[4:52, 18:86] == 5.), arm

    for bad in (x[:-1], x + 2., np.full_like(x, np.nan)):
        try:
            alg.predict(bad)
        except ValueError:
            continue
        raise AssertionError("invalid image accepted")


if __name__ == "__main__":
    rng = np.random.default_rng(285)
    check_costs(rng)
    check_margins(rng)
    check_states()
    check_shifts(rng)
    print("OK: R273 costs, 5250 scalar lookups, three states, signs and known 5 px shift")
