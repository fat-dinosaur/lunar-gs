"""R381. Enumerate small groups using the original CPU footprint and thresholds."""

from io import BytesIO
from itertools import product
from pathlib import Path
import runpy

import numpy as np

lib = runpy.run_path(str(Path(__file__).with_name("trial.py")))
ac = lib["ac"]
rig = lib["field"].Rig(150, 36, 120., 120., 72., 18., 1.)


def make(pos, d, alpha, gray):
    n = len(d)
    u, v = np.array(pos, dtype=float).T
    scale = np.sqrt(1/(2*np.log(4.))-0.3)
    screen = ac.Screen(np.c_[u+d, d, np.full((n, 2), np.log(scale))], v, np.full(n, scale),
                       np.zeros((n, 2)), np.full(n, alpha), np.array(gray, dtype=float))
    return ac.lift(rig, screen, 0.5, lib["lineage"](n))


def project(state, delta):
    data = ac.recenter76.transport(rig, state, delta)
    f = BytesIO()
    np.savez(f, **data)
    f.seek(0)
    saved = ac.field.read(f)
    assert all(np.array_equal(saved[k], data[k]) for k in ac.field.KEYS)
    views = ac.recenter76.views(rig, saved)
    return (np.stack([v["image"] for v in views]), np.stack([v["alpha"] for v in views]),
            np.minimum(views[0]["visibility"], views[1]["visibility"]))


def enumerate_moves(state, observed, radius):
    n = len(state["xyz"])
    rows = {}
    for delta in product((-radius, 0, radius), repeat=n):
        image, alpha, visible = project(state, delta)
        rows[delta] = float(((image-observed)**2).sum()), visible, alpha
    keep = (0,)*n
    assert np.min(rows[keep][1]) >= 0.5
    passed = [(loss, delta) for delta, (loss, v, _) in rows.items() if v.min() >= 0.5]
    passed.sort()
    # Local evidence only. Also check the unrestricted alternatives for ties.
    loss, move = passed[0]
    tied = any(abs(other-loss) <= 1e-12 and alt != move
               for alt, (other, _, _) in rows.items())
    return rows, keep if tied else move


def main():
    if not __debug__:
        raise RuntimeError("请启用断言")
    stacked = make([(10, 10)]*3, [100]*3, 0.8, [1]*3)
    v = project(stacked, [0]*3)[2]
    assert np.allclose(v, [1, 0.55, 0.4025], atol=1e-10, rtol=0)
    print("coincident", v)
    for target, color in [((-1, -1, 0), 0.25), ((1, -1, 0), 0.25), ((1, -1, 0), 0.5)]:
        field = make([(11, 10), (10, 10), (10, 15)], [102, 100, 101],
                     0.95, [color, 0.5, 1])
        observed, opacity, _ = project(field, target)
        rows, move = enumerate_moves(field, observed, 1)
        old = rows[(0, 0, 0)]
        print("goal", target, "first gray", color, "picked", move)
        if color == 0.5:
            assert move == (0, 0, 0) and old[0] < 1e-20
            assert np.max(abs(old[2]-opacity)) < 1e-10
        else:
            assert move == target
            for trial in [(0, 0, 0), (target[0], 0, 0), (0, -1, 0), target, (-1, -1, -1)]:
                print(trial, round(rows[trial][0], 10), round(rows[trial][1][1], 8))
            for alt in ((target[0], 0, 0), (0, -1, 0)):
                assert rows[alt][0] >= old[0] or min(rows[alt][1]) < 0.5
            if target[0] < 0:
                assert np.allclose([old[0], rows[-1, 0, 0][0], rows[0, -1, 0][0],
                                    rows[-1, -1, -1][0]],
                                   [0.208884, 0.247528, 0.043898, 1.269141], atol=1e-6, rtol=0)
    field = make([(13, 10), (7, 10)], [102, 100], 0.8, [1, 0.5])
    rows, move = enumerate_moves(field, project(field, (3, 0))[0], 3)
    print("new contact", move, [(d, round(rows[d][0], 9)) for d in ((0, 0), (3, 0), (0, -3), (3, -3))])
    assert move == (3, 0) and rows[0, 0][0] > rows[0, -3][0] > rows[3, -3][0] > 0
    assert abs(rows[3, -3][1][1]-0.55) < 1e-8


if __name__ == "__main__":
    main()
