"""Small analytic witnesses and dependency tests. No blind inputs needed."""
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE.parents[2]/"05_算法代码"/"ellipsoid_gs"),
                str(BASE.parent/"R398"/"opponent")]
import repair84 as ak
from classical import estimate

gs = ak.gs


def miniature(steep=False):
    y, x = 4, 24
    left = np.zeros((9, 32))
    right = np.full_like(left, .1)
    old = np.full_like(left, np.nan)
    old[y, x] = 15.
    d = np.full_like(old, 3.)
    dx = np.arange(-4, 5)
    profile = ([.1, .1, .1, .4, .7, .8, .9, .9, .9] if steep
               else [.1, .1, .1, .1, .7, .9, .9, .9, .9])
    left[y, x+dx] = profile
    right[y, x-3+dx] = profile
    right[y, x-15:x-10] = .9
    right[y, x-15] = .7 if steep else .9
    true = 15.+.50*dx if steep else 15.25
    np.testing.assert_allclose(np.interp(x+dx-true, np.arange(32), right[y]), profile, atol=1.e-14)
    p = gs.Pair(left, right, old, 100., .10, 16., 4.)
    _, _, picked = ak._gates(p, d, p.known)
    assert picked[y, x]
    checked = ak.continuous(p, ak.Choice(d, picked))
    assert bool(checked.take[y, x]) == steep
    return float(ak._continuous_min(p, np.array([y]), np.array([x]), np.array([3.]))[0])


def mixed():
    h, w = 12, 22
    d = np.full((h, w), np.nan)
    d[6, 13:15] = [10., 5.]
    p = gs.Pair(np.zeros_like(d), np.zeros_like(d), d, 100., .10, 10., 6.)
    shifts = []
    for scale in (.285, .52):
        state = gs.lift(p, d, np.zeros((h, w, 2)), np.full((h, w, 2), scale),
                        np.full_like(d, .04))
        _, _, z = gs.render(p, gs.reload_field(gs.dump(state)), 0)
        front = .96*np.exp(-.5/(scale**2+.125**2)) if 3*np.hypot(scale, .125) >= 1. else 0.
        exact = front/(front+.96*(1.-front))
        np.testing.assert_allclose(2.-z[6, 14], exact, atol=2.e-14)
        shifts.append(1000.*exact)
    return shifts


def purity():
    rng = np.random.default_rng(7824)
    left = rng.uniform(.1, .9, (24, 48))
    right = np.roll(left, -6, axis=1)
    old = np.full_like(left, 10.)
    camera = (100., .1, 23., 11.)
    p = gs.Pair(left, right, old, *camera)
    f0, c0 = ak.proposals(p, estimate)
    f1, c1 = ak.proposals(gs.Pair(left, right, old-4., *camera), estimate)
    for a, b in zip((*f0, *c0), (*f1, *c1)):
        assert np.array_equal(a, b)
    ll, rr = left.copy(), right.copy()
    ll[::2] = rng.random(ll[::2].shape)
    rr[::2] = rng.random(rr[::2].shape)
    f2, c2 = ak.proposals(gs.Pair(ll, rr, old, *camera), estimate)
    assert not np.array_equal(f0[0][::2], f2[0][::2])
    assert all(np.array_equal(a[::2], b[::2]) for a, b in zip(c0, c2))
    state, take = ak.repair(left, right, old, *camera, estimate)
    assert len(state["id"]) == left.size and take.any()
    assert ak.repair(left, right, old*np.nan, *camera, estimate)[0] is None


if __name__ == "__main__":
    print("continuous far RMS, half-grid and missing-slope cases", miniature(), miniature(True))
    print("rear shift, mm", mixed())
    purity()
    print("anchor and held-row invariance, export/reload and empty input passed")
