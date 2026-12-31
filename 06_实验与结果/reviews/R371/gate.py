"""R371 多层共享灰度的必要条件，外加两核分支复算。"""

from math import expm1, log1p, exp, isfinite
from dataclasses import replace
from pathlib import Path
import runpy


def color_interval(segments, observed, cap, tolerance, sky=0.0):
    """输入由近到远的恒色段 (不透明度, 灰度)。输出下限大于上限表示拒冻。

    段已按所有区间端点切开。重合部分必须给出混合后的等效段，
    不能直接把重叠核按中心当作前后两个整段。
    """
    if not (isfinite(observed) and isfinite(tolerance) and tolerance >= 0
            and 0 < cap <= 1 and 0 <= sky <= 1):
        raise ValueError("亮度或界限无效")
    prefix = [(1.0, 0.0)]
    t, f = prefix[0]
    for opacity, gray in segments:
        if not (0 <= opacity <= 1 and 0 <= gray <= 1):
            raise ValueError("仅支持 [0,1] 内的消光份额和灰度")
        f += t*opacity*gray
        t *= 1-opacity
        if t > 0:
            prefix.append((t, f))
    f += t*sky
    lo, hi = observed-tolerance, observed+tolerance
    if lo <= f <= hi:
        return 0.0, 1.0
    delta = ((lo if lo > f else hi)-f)/cap
    cuts = [(f-part+delta)/trans for trans, part in prefix]
    if lo > f:
        return max(0., min(cuts)), 1.
    return 0., min(1., max(cuts))


def common(intervals):
    limits = list(intervals)
    return max([0.]+[x for x, _ in limits]), min([1.]+[y for _, y in limits])


def build(front, points, image, tol):
    rows = {}
    for (eye, x), value in zip(points, image, strict=True):
        delta = (x-front.u+eye*front.d)/front.sigma(eye)
        layer = -expm1(log1p(-front.alpha)*exp(-delta**2/2))
        rows[eye, x] = color_interval([(layer, front.gray)], value, 0.8, tol)
    return rows


def main():
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    cases = []
    for a, b in ((0., 1.), (1., 0.)):
        stack = [(0.9, a), (0.9, b)]
        middle = 0.9*a+0.1*(0.8*0.5+0.2*0.9*b)
        f = 0.9*a+0.09*b
        for y in (0.2*f+0.4, middle, f+0.004):
            lo, hi = color_interval(stack, y, 0.8, 1e-12)
            assert lo <= 0.5 <= hi
        cases.append(color_interval(stack, middle, 0.8, 1e-12))
    print("multi-layer intersection", common(cases))

    env = runpy.run_path(str(Path(__file__).with_name("joint.py")))
    pair = env["api"]
    front, truth = env["FG"], env["target"]
    points = env["samples"]
    for d in (4, 3):
        frozen = replace(front, d=d)
        intervals = build(frozen, points, truth, 1e-12)
        lo, hi = common(intervals.values())
        assert common(build(frozen, points, truth, 1.0).values()) == (0, 1)
        if lo > hi:
            # 只有一个竞争核。本例可以直接组成二核试探，拒冻本身不作归因。
            two = common(intervals[1, x] for x in (10, 13))
            assert d == 3 and two[0] > two[1]
            _, (_, updated), loss, why = env["joint"](False)
            assert why != "rank" and loss < 1e-6 and abs(updated.d-1) < 0.05
            mode = "both"
        else:
            # 非空不保证可更新。此处重放早已登记的已知背景核灰度小例。
            assert d == 4 and lo <= 0.4 <= hi
            updated, trace = pair["estimate"](frozen, [front, env["BG"]])
            assert trace[-1, 0] < 1e-6 and abs(updated.d-1) < 0.03
            mode = "single"
        print("interval, example branch, final d:", lo, hi, mode, updated.d)


if __name__ == "__main__":
    main()
