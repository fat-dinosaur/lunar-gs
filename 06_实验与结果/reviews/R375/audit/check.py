"""R375 的独立枚举验算。人工深度单位为米。只读待验函数，向标准输出写 JSON。"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement as cwr
from itertools import product
import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "05_算法代码" / "ellipsoid_gs"))
from raybox77 import raybox


def score(z, a):
    """按深度重排后累计首个命中的概率和一阶矩，不用 1 减尾透射率。"""
    prob = moment = F(0)
    for i in sorted(range(len(z)), key=z.__getitem__):
        hit = (1 - prob) * a[i]
        prob += hit
        moment += z[i] * hit
    return (moment / prob if prob else None), prob


@lru_cache(maxsize=1200)
def at(point):
    return score(*(tuple(c) for c in zip(*point)))[0] if point else None


def oracle(boxes, small=False):
    """小网格枚举所有格值。非等距例枚举所有深度端点格与各自不透明度端点。"""
    b = tuple(tuple(map(F, row)) for row in boxes)
    zs = (F(1), F(2), F(3)) if small else sorted({v for row in b for v in row[:2]})
    grids = []
    for z0, z1, a0, a1 in b:
        az = (F(0), F(1, 2), F(1)) if small else sorted({a0, a1})
        grids.append([(z, a) for z in zs for a in az if z0 <= z <= z1 and a0 <= a <= a1])
    lo = hi = None
    miss = False
    count = 0
    for point in product(*grids):
        count += 1
        value = at(point)
        if value is None:
            miss = True
        elif lo is None:
            lo = hi = value
        else:
            lo, hi = min(lo, value), max(hi, value)
    return (lo, hi, miss), count


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def evaluate(boxes, expected, mode):
    columns = tuple(zip(*boxes)) if boxes else ((),) * 4
    got = raybox(*columns, mode=mode)
    require(got.unanswered == expected[2], "unanswered")
    errors = [0, 0, 0, 0]
    n = len(boxes)
    for side, target in zip(("minimum", "maximum"), expected[:2]):
        witness = getattr(got, side)
        require((witness is None) == (target is None), side + ".missing")
        if witness is None:
            continue
        z, a, order = tuple(witness.z), tuple(witness.alpha), list(witness.order)
        require(len(z) == len(a) == n, side + ".length")
        require(sorted(order) == list(range(n)), side + ".permutation")
        require([z[i] for i in order] == sorted(z), side + ".order")
        for i, (z0, z1, a0, a1) in enumerate(boxes):
            require(z0 <= z[i] <= z1 and a0 <= a[i] <= a1, side + ".outside")
        actual, p = score(tuple(map(F, z)), tuple(map(F, a)))
        require(actual is not None, side + ".transparent")
        if mode == "exact":
            vals = z + a + (witness.D, witness.coverage)
            require(all(isinstance(x, F) for x in vals), side + ".type")
            require(actual == witness.D == target, side + ".D")
            require(p == witness.coverage, side + ".coverage")
        else:
            require(0 < witness.coverage <= 1, side + ".coverage")
            require(math.isfinite(witness.D) and witness.D > 0, side + ".D")
            here = (steps(actual, target), steps(witness.D, actual),
                    steps(witness.D, target), steps(witness.coverage, p))
            errors = [max(x, y) for x, y in zip(here, errors)]
    return errors


def steps(a, b):
    """正数的 binary64 位型按无符号整数单调递增。先各自正确舍入。"""
    return abs(int.from_bytes(struct.pack(">d", float(a))) -
               int.from_bytes(struct.pack(">d", float(b))))


def point(z, a):
    return tuple((x, x, y, y) for x, y in zip(z, a, strict=True))


def extra():
    boxes = ((F(1, 5), F(8, 3), F(1, 7), F(8, 9)), (1, 3, 0, 1),
             (F(2, 3), F(7, 2), F(1, 3), F(3, 5)), (2, 2, 0, F(5, 8)))
    yield "rational_cross", boxes
    yield "rational_reverse", boxes[::-1]
    yield "nonunique", point((2, 2, 2, 2), (F(1, 7), 1, 0, F(2, 9)))
    yield "very_close", ((1, 1, 0, F(1, 3)), (1 + F(1, 10**60), 2, F(1, 8), 1))
    yield "huge_integer", ((10**350, 10**351, 1, 1),)


def stress():
    """有限浮点输入。所有深度均为正的正常数，不透明度允许次正规数。"""
    t, s = math.ulp(0.0), sys.float_info.min
    u, m = math.nextafter(1.0, 0.0), sys.float_info.max
    yield "empty", ()
    yield "none", point((1., 3.), (0., 0.))
    yield "optional", ((1., 2., 0., t), (1., 3., 0., t))
    yield "tiny_cover", point((1., 2., 6.), (t, t, t))
    yield "tiny_mean", point((s, 2*s), (t, t))
    yield "tiny_normal", point((s, 2*s, 4*s), (s, t, 2*s))
    yield "tiny_huge", point((s, m), (t, t))
    yield "underflow_hit", point((s, m), (u, t))
    yield "underflow_tail", point((s,) * 22 + (m,), (u,) * 22 + (1.,))
    yield "near_one", point((s, m), (u, 1.))
    yield "opaque", ((2., 5., 1., 1.), (1., 7., 1., 1.), (3., 4., 0., u))
    yield "same_max", point((m,) * 4, (.1, .2, .3, .4))
    yield "same_max_tiny", point((m, m), (t, t))
    yield "near_tie", ((1., 1., t, u), (1. + math.ulp(1.), 1. + 2 * math.ulp(1.), t, 1.))
    yield "decimal", ((.1, .2, .7, .8), (.11, .9, .3, .9), (.21, .4, .1, .55))
    yield "extreme_cross", ((s, m, 0., u), (s, m, t, t), (1., m, t, 1.))
    yield "tail_free", ((s, s, u, 1.), (m, m, t, 2*t))
    yield "zero_hidden", point((1., m, s, 1.), (1., 1., 0., .5))


def invalid():
    yield "length", ([1], [2], [0], [])
    for k, v in enumerate(((-1, 1, 0, 1), (0, 2, 0, 1), (2, 1, 0, 1),
                           (1, 2, -1, 1), (1, 2, 0, 2), (1, 2, 1, 0))):
        yield "bounds_" + str(k), tuple([x] for x in v)
    for i, bad in product(range(4), (math.inf, -math.inf, math.nan)):
        col = ([1], [2], [0], [1])
        col[i][0] = bad
        yield "finite_" + str(i) + "_" + str(bad), col


def audit_outer(boxes, expected):
    """另查 binary64 输入的外包。直接用有理数真值比较端点，不对真值作浮点取整。"""
    cols = tuple(tuple(map(float, col)) for col in zip(*boxes)) if boxes else ((),) * 4
    outer = raybox(*cols, mode="float").outer
    if expected[0] is None:
        require(outer is None, "unanswered_outer")
        return False
    lo, hi = outer
    require(lo <= expected[0] <= expected[1] <= hi, "missed_outer")
    return not (math.isfinite(lo) and math.isfinite(hi))


def main():
    failures = []
    exact_failed = 0
    exact_tests = 0
    outer_tests = unbounded = outer_failed = 0
    outer_examples = []

    def verify_outer(tag, boxes, expected):
        nonlocal outer_tests, unbounded, outer_failed
        outer_tests += 1
        try:
            unbounded += audit_outer(boxes, expected)
        except Exception as exc:
            outer_failed += 1
            if len(outer_examples) < 8:
                outer_examples.append([tag, repr(boxes), type(exc).__name__, str(exc)[:120]])

    def check(tag, boxes, small=False):
        nonlocal exact_failed, exact_tests
        expected, n = oracle(boxes, small)
        exact_tests += 1
        try:
            evaluate(boxes, expected, "exact")
        except Exception as exc:
            exact_failed += 1
            if len(failures) < 8:
                failures.append([tag, repr(boxes), type(exc).__name__, str(exc)[:120]])
        return expected, n

    grid = [z + a for z, a in product(cwr((1, 2, 3), 2), cwr((0, F(1, 2), 1), 2))]
    counts = {}
    for n in range(4):
        total = states = never = sometimes = 0
        for boxes in cwr(grid, n):
            expected, q = check("grid", boxes, True)
            total += 1
            states += q
            verify_outer('grid', boxes, expected)
            never += expected[0] is None
            sometimes += expected[0] is not None and expected[2]
        counts[n] = dict(boxes=total, states=states, always_unanswered=never,
                         sometimes_unanswered=sometimes)
    require(sum(row["boxes"] for row in counts.values()) == 9139, "grid size")

    for tag, boxes in extra():
        check(tag, boxes)

    warnings = []
    results = {}
    for tag, boxes in stress():
        expected, _ = check(tag, boxes)
        verify_outer(tag, boxes, expected)
        try:
            errors = evaluate(boxes, expected, "float")
        except Exception as exc:
            results[tag] = [type(exc).__name__, str(exc)[:120]]
            warnings.append(tag)
        else:
            results[tag] = errors
            if max(errors) > 16:
                warnings.append(tag)

    bad = []
    invalid_tests = 0
    for mode, (tag, cols) in product(("exact", "float"), invalid()):
        invalid_tests += 1
        try:
            raybox(*cols, mode=mode)
        except (TypeError, ValueError, OverflowError):
            continue
        except Exception as exc:
            bad.append([mode, tag, type(exc).__name__])
        else:
            bad.append([mode, tag, "accepted"])

    print(json.dumps(dict(
        grid=counts, exact_cases=exact_tests, exact_failures=exact_failed, examples=failures,
        invalid_cases=invalid_tests, invalid_failures=bad,
        outer_cases=outer_tests, outer_failures=outer_failed,
        outer_examples=outer_examples, unbounded=unbounded,
        float_columns=["witness_vs_optimum", "reported_vs_witness",
                       "reported_vs_optimum", "coverage_vs_witness"],
        float_steps=results, float_warnings=warnings
    ), indent=2, ensure_ascii=True))
    return int(bool(bad or exact_failed or outer_failed or warnings))


if __name__ == "__main__":
    raise SystemExit(main())
