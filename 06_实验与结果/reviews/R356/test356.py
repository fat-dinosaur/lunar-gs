"""No local data. Counterexamples compare per-ray moments without a training claim."""
from fractions import Fraction as Q
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit356 import bins, layers, loss


def moments(*rows):
    a, az = Q(0), Q(0)
    for z, opacity in rows:
        assert 0 < opacity < Q(99, 100)
        w = (1-a)*opacity
        a += w
        az += w*z
    return a, az/a


def check():
    # Z differences in metres. Exactly 1 m is within; a missing answer costs 1 m.
    z = np.array([6., 4., 7., 0.])
    t = np.full_like(z, 5.)
    all_ok = np.ones_like(z, bool)
    ok = z > 0
    a = loss(z, ok, t, all_ok)
    assert (a["over_m"], a["missing"], a["fail"], a["capped_mm"]) == (1, 1, 2, 1000.)
    assert a["bias_mm"] == 2000/3 and a["mae_mm"] == 4000/3
    assert loss(z, ~all_ok, t, ok)["mae_mm"] is None
    assert loss(z, ok, t, ~all_ok)["capped_mm"] is None
    v = {"hard_init": (z, ok), "hard_mid": (z, ok), "hard_final": (t, all_ok)}
    r = layers(v, t, all_ok)
    assert r["paired"]["better"] == 3 and r["holes"]["final"]["answered"] == 1
    b = bins(np.array([-1., 4., 5., 0., -8.]), np.array([-1., -2., 2., 0., 1.]))
    assert (b["bins"], b["near"], b["far"], b["over_by_bin"]) == ([2, 1, 2], 1, 1, [0, 1, 1])
    # Identical occupancy and first moment, different number and direction of contributors.
    for u in (Q(1, 4), Q(1, 2)):
        assert (moments((Q(25, 4), 3*u/2)) ==
                moments((5, u), (Q(35, 4), u/(2*(1-u)))) == (3*u/2, Q(25, 4)))
    # Both have a distant root. The same observed failure has opposite deletion outcomes.
    p, q = (6, Q(54, 100)), (Q(135, 19), Q(855, 1000))
    assert moments(p, (9, Q(18, 23))) == moments(q, (9, Q(9, 29))) == (Q(9, 10), Q(36, 5))
    assert moments(p)[1] == 6 and moments(q)[1]-6 > 1


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    check()
    print("R356 aggregate and exact ray checks passed")
