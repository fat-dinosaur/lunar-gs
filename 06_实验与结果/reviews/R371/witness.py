"""R371 事后见证点与已登记两核结果的回归断言。"""

from dataclasses import replace
from pathlib import Path
import runpy

import numpy as np

folder = Path(__file__).parent
pair = runpy.run_path(str(folder / "pair.py"))
gate = runpy.run_path(str(folder / "joint.py"))
bound = runpy.run_path(str(folder / "bounds.py"))
fg, bg = pair["FG"], pair["BG"]
bad = replace(fg, d=3)
image = pair["render"]([fg, bg])


def witness():
    def right(x):
        _, T = bound["foreground"](bad, 1, x)
        return image[pair["SAMPLES"].index((1, x))], 1-T

    i8, p8 = right(8)
    min_b = (i8-p8) / (0.8*(1-p8))
    i15, p15 = right(15)
    assert i15 < 0.8*min_b
    max_f = i15/p15
    i10, p10 = right(10)
    maximum = max(max_f*p10 + 0.8*(1-p10), 0.2*max_f*p10 + 0.8)
    print("B min, F max, col10 max, col10 data:", min_b, max_f, maximum, i10)
    assert np.allclose([min_b, max_f, maximum, i10],
                       [0.67758, 0.13415, 0.82258, 0.83936], atol=1e-4, rtol=0)
    assert i10 > maximum


def regression():
    assert not gate["bounds"](fg, bg.gray)
    assert not gate["bounds"](fg)
    for c in (0.4, None):
        assert gate["bounds"](bad, c)
    _, trace = pair["estimate"](bad, [fg, bg])
    assert abs(trace[2, 2]-1) < 0.06 < 0.5 < abs(trace[-1, 2]-1)
    assert trace[-1, 0] < trace[2, 0]
    p, _ = pair["estimate"](fg, [fg, bg])
    assert max(abs(p.d-1), abs(p.left-2), abs(p.right-1.6)) < 0.03
    for free in (False, True):
        _, (a, b), loss, why = gate["joint"](free)
        assert why != "rank"
        if free:
            assert abs(b.d-1) < 0.15 and min(b.left, b.right) >= 1
            assert b.gray > 0.01 and loss < 1e-6
        else:
            assert max(abs(a.d-4), abs(b.d-1)) < 0.05 and loss < 1e-6


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    witness()
    regression()
