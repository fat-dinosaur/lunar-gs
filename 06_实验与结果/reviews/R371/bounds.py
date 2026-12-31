"""R371，已知合成模型内的可行亮度界与隔离核反解。"""

from dataclasses import replace
from math import exp, log, log1p, sqrt
from pathlib import Path
import runpy

import numpy as np

api = runpy.run_path(str(Path(__file__).with_name("pair.py")))
front, back = api["FG"], api["BG"]
samples = api["SAMPLES"]


def foreground(obj, eye, x):
    r = (x-obj.u+eye*obj.d) / obj.sigma(eye)
    trans = exp(log1p(-obj.alpha)*exp(-0.5*r*r))
    return obj.gray*(1-trans), trans


def screen(photo, obj, mode):
    # p<=0.8。free 允许每射线独立选暗核灰度，连空间一致性也放宽。
    wrong, sse = [], 0.
    for (eye, x), observed in zip(samples, photo, strict=True):
        f, t = foreground(obj, eye, x)
        lo, hi = min(f, 0.32+0.2*f), f+0.32*t
        if mode == "ordered":
            lo = f
        elif mode == "free":
            lo, hi = 0.2*f, f+0.8*t
        dist = max(0., lo-observed, observed-hi)
        sse += dist*dist
        if dist > 1e-12:
            wrong.append((eye, x))
    return wrong, sse


def invert(photo, obj, eye, alpha, gray):
    xs = np.array([7, 9, 11])
    values = []
    for x in xs:
        f, t = foreground(obj, eye, x)
        p = (photo[samples.index((eye, x))]-f)/(t*gray)
        if not (0 < p <= alpha + 1e-12):
            raise ValueError("不符合完全分层的前向模型")
        values.append(log(log1p(-p)/log1p(-alpha)))
    a, b, c = np.linalg.solve(np.vander(xs, 3), values)
    if a >= 0 or abs(c-b*b/(4*a)) > 1e-9:
        raise ValueError("不能写成已知峰值的高斯")
    return -b/(2*a), sqrt(-0.5/a)


def main():
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    photo = api["render"]([front, back])
    for mode in ("any", "ordered", "free"):
        assert not screen(photo, front, mode)[0]
        wrong, cost = screen(photo, replace(front, d=3), mode)
        print(mode, len(wrong), cost, wrong)
        if mode != "free":
            assert all(eye == 1 for eye, _ in wrong)
            n, expected = (7, 0.1190453) if mode == "any" else (9, 0.2034160)
            assert len(wrong) == n and abs(cost-expected) < 1e-6
        else:
            assert cost <= 0.1190453
    for eye in (0, 1):
        u, s = invert(photo, front, eye, 0.8, 0.4)
        print("eye, center, width", eye, u, s)
        assert abs(u-(back.u-eye*back.d)) < 1e-9 and abs(s-back.sigma(eye)) < 1e-9


if __name__ == "__main__":
    main()
