"""高精度正向复核。只用标准库和同目录的独立求根程序。"""

import json
import sys
from decimal import Decimal as D, getcontext
from fractions import Fraction as Q
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact import adam, inverse

getcontext().prec = 110
TOL = D("1e-65")


def num(q):
    return D(q.numerator) / D(q.denominator)


def close(a, b, tol=TOL):
    assert abs(a-b) < tol * max(1, abs(a), abs(b)), (a, b)


def evaluate(root):
    return root.decimal(110)


def bisect(fun, left, right):
    a = fun(left)
    for _ in range(270):
        mid = (left+right)/2
        b = fun(mid)
        if not b:
            return mid
        if (a < 0) == (b < 0):
            left = mid
        else:
            right = mid
    return (left+right)/2


def compare(args):
    """独立按导数异号找极点，再按正向函数异号找根，不用平方求根公式。"""
    qp, qw, qc, qe, qt, bounds = args
    out = inverse(*args)
    p, w, c, e, target, left, right = map(num, (qp, qw, qc, qe, qt, *bounds))

    def value(x):
        return (x+p) / ((c*(x*x+w)).sqrt()+e)

    def derivative(x):
        # 正向商法则。只在 w>0 时调用。
        s = (c*(x*x+w)).sqrt()
        return (s+e-(x+p)*c*x/s) / (s+e)**2

    cuts = [left, right]
    if not w:
        if left < 0 < right:
            cuts.insert(1, D(0))
    elif derivative(left) * derivative(right) < 0:
        cuts.insert(1, bisect(derivative, left, right))

    values = [value(x) for x in cuts]
    actual = min(max(target, min(values)), max(values))
    close(evaluate(out.step), actual)
    assert out.chosen is not None
    chosen = evaluate(out.chosen)
    assert left-TOL <= chosen <= right+TOL
    close(value(chosen), actual)
    if out.ray is not None:
        start, stop = map(num, out.ray)
        assert left <= start <= stop <= right and not w
        assert (start, stop) == ((max(left, D(0)), right) if p > 0
                                 else (left, min(D(0), right)))
        for x in (start, (start+stop)/2, stop):
            close(value(x), target)
        return "ray"
    real = {x for x in cuts if abs(value(x)-target) < TOL}
    for a, b in zip(cuts, cuts[1:]):
        if a in real or b in real:
            continue
        if (value(a)-target) * (value(b)-target) < 0:
            real.add(bisect(lambda x: value(x)-target, a, b))
    assert len(real) == len(out.roots), (args, out, real)
    for x, root in zip(sorted(real), sorted(map(evaluate, out.roots))):
        close(root, x)
        close(value(root), target)
    if real:
        close(min(map(abs, real)), abs(chosen))
    return str(len(real))


def fixtures():
    def solve(y, p=2, w=1, clip=None):
        return inverse(p, w, 1, 1, y, clip)

    assert solve(0).chosen.cmp(-2) == 0
    assert solve(1).chosen.cmp(0) == 0
    assert solve(-1).chosen is None
    assert solve(1, 1).chosen is None
    assert solve(1, 1, 0).ray == (0, None)
    assert solve(-1, -1, 0, (-3, 4)).ray == (-3, 0)
    assert solve(1, 1, 0, (-3, -2)).step.cmp(Q(-1, 3)) == 0
    assert solve(2, 1, 0).step.cmp(1) == 0
    assert solve(1, 0, 0).chosen is None
    assert solve(1, 0, 0, (-5, 5)).step.cmp(Q(5, 6)) == 0
    assert solve(0, clip=(-1, 1)).chosen.cmp(-1) == 0
    assert solve(Q(5, 4)).chosen.cmp(Q(4, 3)) == 0
    assert solve(2, clip=(-10, 10)).chosen.cmp(Q(4, 3)) == 0
    assert len(solve(Q(6, 5), clip=(0, 2)).roots) == 1
    assert len(solve(Q(6, 5), clip=(1, 4)).roots) == 1
    # w=0 时 x=0 的尖点。
    assert solve(3, 2, 0).chosen.cmp(0) == 0
    assert solve(Q(3, 2), 2, 0).chosen.cmp(Q(-1, 5)) == 0
    # 跨过一次退化和重根。保留原始有理输入。
    tiny = Q(1, 10**40)
    cases = [1-tiny, Q(1), 1+tiny, Q(5, 4)-tiny, Q(5, 4), Q(5, 4)+tiny]
    counts = []
    for t in cases:
        out = solve(t)
        counts.append(len(out.roots))
        for root in out.roots:
            x = evaluate(root)
            close((x+2) / ((x*x+1).sqrt()+1), num(t))
    assert counts == [1, 1, 2, 2, 1, 0]
    x = max(map(evaluate, solve(1+tiny).roots))
    close(x * num(tiny), D(1), D("1e-38"))
    return {"roots_near_asymptote_and_peak": counts, "far_root": format(x, ".6E")}


def trajectory():
    """从零初始化正推一条历史。两个合法梯度让下一次更新方向相反。"""
    b1, b2, eps = Q(3, 4), Q(9, 16), Q(1, 10)
    m, v = (1-b1)*Q(4, 3), (1-b2)*Q(4, 3)**2
    ans = adam(m, v, 2, b1, b2, eps, 1, Q(10, 11))
    pair = [Q(3, 4), Q(589, 300)]
    assert len(ans.roots) == 2
    assert all(any(x.cmp(g) == 0 for x in ans.roots) for g in pair)
    assert ans.chosen.cmp(pair[0]) == 0
    third = []
    for g in pair:
        mt, vt = m, v
        for t, gradient in enumerate((g, Q(-3, 2)), start=2):
            mt = b1*mt + (1-b1)*gradient
            vt = b2*vt + (1-b2)*gradient**2
            step = num(mt/(1-b1**t)) / (num(vt/(1-b2**t)).sqrt()+num(eps))
            if t == 2:
                close(step, num(Q(10, 11)))
            else:
                assert mt == 3*(g-1)/16
                third.append(step)
    assert third[0] < 0 < third[1]
    return {"second_gradients": list(map(str, pair)),
            "third_steps": [format(x, ".12f") for x in third]}


def clipped_example():
    """常用参数。大根再截断会错失区间中合法的小根。"""
    b1, b2, eps = Q(9, 10), Q(999, 1000), Q(1, 10**8)
    args = (1-b1, 1-b2, 2, b1, b2, eps, 1, Q(9, 10))
    answer, clipped = adam(*args), adam(*args, clip=(-1, 1))
    roots = sorted(map(evaluate, answer.roots))
    assert len(roots) == 2 and 0 < roots[0] < 1 < roots[1]
    assert len(clipped.roots) == 1
    close(evaluate(clipped.chosen), roots[0])
    third = []
    for g in roots + [D(1)]:
        m, v = num(1-b1), num(1-b2)
        for t, gradient in enumerate((g, D(-2)), start=2):
            m = num(b1)*m + num(1-b1)*gradient
            v = num(b2)*v + num(1-b2)*gradient**2
            step = m / num(1-b1**t) / ((v/num(1-b2**t)).sqrt()+num(eps))
            if t == 2 and g == 1:
                clipped_step = step
                close(step, 1/(1+num(eps)))
            elif t == 2:
                close(step, D("0.9"))
            else:
                third.append(step)
    assert third[0] < 0 < third[1]
    return {"second_roots": [format(x, ".12f") for x in roots],
            "step_clipping_large": format(clipped_step, ".12f"),
            "unclipped_third": [format(x, ".12f") for x in third[:2]]}


def main():
    if not __debug__:
        raise RuntimeError("不得关闭断言")
    rng = Random(347)
    counts = dict.fromkeys(["0", "1", "2", "ray"], 0)
    cases = [(p, w, 1, 1, y, bounds)
             for p in (-2, -1, 0, 1, 2)
             for w in (0, 1)
             for y in (-2, Q(-5, 4), Q(-6, 5), -1, 0, 1, Q(6, 5), Q(5, 4), 2)
             for bounds in [(-5, 5), (-3, -1), (0, 2), (0, 0)]]
    for _ in range(640):
        a, b = sorted((Q(rng.randint(-30, 30), 3), Q(rng.randint(-30, 30), 3)))
        cases.append((Q(rng.randint(-40, 40), 5), Q(rng.randint(0, 30), 4),
                      Q(rng.randint(1, 8), 8), Q(rng.randint(1, 12), 7),
                      Q(rng.randint(-30, 30), 10), (a, b)))
    for args in cases:
        counts[compare(args)] += 1
    print(json.dumps({"closed_cases": len(cases), "counts": counts,
                      **fixtures(), **trajectory(), "usual": clipped_example()}, indent=2))


if __name__ == "__main__":
    main()
