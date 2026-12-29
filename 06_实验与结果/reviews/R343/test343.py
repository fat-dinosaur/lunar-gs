"""R343 adversarial fixtures. No measured data or reference input."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field343 import g, replay, weights
from stress343 import blend
from cross.scalar import scalar, _selfcheck


def field(z, alpha, shift):
    u, v = 640.+np.asarray(shift), 192.
    x, y, depth = g.xyz(u, v, np.asarray(z))
    n = len(z)
    return dict(xyz=np.column_stack([x, y, depth]), scale=np.full((n, 3), .003),
                quat=np.tile([1., 0., 0., 0.], (n, 1)), alpha=np.array(alpha),
                gray=np.linspace(.2, .8, n))


def test():
    _selfcheck()
    d = dict(uv=np.array([[640, 192]]), source=np.array([8.]), truth=np.array([10.]))
    first = field([8., 12.], [.4, 2/3], [0., 5.])
    final = field([8., 12.], [.4, 2/3], [0., 0.])
    r = replay(final, first, np.arange(2), d)
    a = scalar(final, first["xyz"], d["uv"], d["source"])
    for key, value in a.items():
        np.testing.assert_allclose(r[key], value, atol=1e-11)
    for key, value in dict(sd=2., thick=.003, z=10., own=.5, far=.5, away=.5, both=.5,
                           enter=0., stay=0., never=1., solo=.4, own_raw=.4,
                           without_z=12.).items():
        np.testing.assert_allclose(r[key], value, atol=1e-11)
    # At exactly 4 px and exactly 1 m neither incoming condition holds.
    init = field([8., 9.], [.4, 2/3], [0., 4.])
    check = replay(final, init, np.arange(2), d)
    assert check["neighbor"][0] > 0 and check["either"][0] == 0
    # Same root splits. Two descendants may be hidden and then reappear on deletion.
    src = field([9., 4.], [.8, .6], [0., 8.])
    out = field([9., 4., 4.1, 9.2], [.8, .99, .995, .8], [0.]*4)
    r = replay(out, src, np.array([0, 1, 1, 0]), d)
    assert r["solo"][0] > .95 and r["own_raw"][0] == 0
    assert r["external_block"][0] > .95 and 0 < r["stop_loss"][0] < .001
    # If the front family is local instead, deleting it reveals the two back kernels.
    r = replay(out, src, np.array([1, 0, 0, 1]), d)
    np.testing.assert_allclose(r["without_alpha"], .96)
    np.testing.assert_allclose(r["without_z"], (9*.8+9.2*.16)/.96)
    assert r["own"][0] == 1.
    x = np.array([[.001, .34, .9, .99, .34], [.99, .999, .02, .003, .31]])
    w, _ = weights(x)
    A, Z, p = blend(x, np.arange(x.shape[1]), True)
    np.testing.assert_allclose(A[:, None]*p, w)
    np.testing.assert_allclose(Z*A, w @ np.arange(x.shape[1]))
    print("R343 synthetic mixture, threshold, ancestor, exclusion, transmittance tests OK")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    test()
