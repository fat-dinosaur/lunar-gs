"""Artificial NUM89 checks. No stored data, devices or trainer imports."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码/ellipsoid_gs"))
from floor89 import ordered


def exact(z, low, high):
    def mean(a):
        t, n, p = F(1), F(0), F(0)
        for depth, opacity in zip(z, a):
            w = t*F(float(opacity))
            n += w*F(float(depth))
            p += w
            t -= w
        return n/p

    vals = [mean(a) for a in product(*zip(low, high))]
    return float(min(vals)), float(max(vals))


def regression():
    rng = np.random.default_rng(89)
    for w in (1e-18, 1e-100, 1e-300):
        lo, hi = ordered([[1.]], [[w]], [[w]])
        assert lo[0] == hi[0] == 1.
    blocks = []
    for factor in (1., 1e-8, 1e-18, 1e-50, 1e-160, 1e-300):
        for _ in range(6):
            l = rng.random(5)*.5*factor
            h = l+rng.random(5)*.4*factor
            l[0] = h[1] = l[1] = 0.
            if factor == 1:
                l[2] = h[2] = .96
            blocks.append((np.sort(rng.uniform(.25, 120., 5)), l, h))
    blocks += [([1, 2, 9, 9, 12], [0, 1e-18, 0, 0, 0], [1, 1e-17, 0, .96, 1]),
               ([1, 2, 3, 4, 5], [0, 0, 0, 0, 1e-18], [0, 0, 0, 0, 1e-18])]
    data = tuple(np.array(x).T for x in zip(*blocks))
    got = np.asarray(ordered(*data))
    ref = np.asarray([exact(*case) for case in blocks]).T
    np.testing.assert_allclose(got, ref, rtol=5e-15, atol=0.)
    np.testing.assert_array_equal(got[:, :6], ordered(*(a[:, :6] for a in data)))
    print("mixed columns", len(blocks), "max relative", np.max(abs(got/ref-1)))
    z = np.arange(1, 1025, dtype=float)[:, None]
    a = np.full_like(z, .96)
    out = np.asarray(ordered(z, a, a))
    np.testing.assert_allclose(out, 1/.96, rtol=1.e-14)
    for bad, exc in ((0., ValueError), (float.fromhex("0x1p-1074"), FloatingPointError)):
        try:
            ordered([[.25]], [[bad]], [[bad]])
        except exc:
            continue
        raise AssertionError("expected explicit rejection")
    print("single, common path, long tail and failure checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    with np.errstate(all="raise"):
        regression()
