"""R284 独立有理数复算，标准库。激活 py312 后运行 python -B check.py。"""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from pathlib import Path
import json

from classify import classify, directions


WEIGHTS = [(1, 1), (1, 2), (2, 5), (5, 4), (31, 30)]
LENGTHS = [12, 40, 300, 10**4, 10**8, 10**20, 10**36]
BUDGET = Q(4, 3)
EPS = Q(1, 10**30)
BASE = {"B": (Q(1), Q(0)), "C": (Q(0), Q(1)), "Y": (Q(0), Q(0))}


def example(beta, gamma, tiny=False):
    """按归一化坐标取正投影六边形的四条边与内部。"""
    beta, gamma = Q(beta), Q(gamma)
    alpha = beta + gamma
    points = dict(BASE)
    sw = {"A": (Q(1), Q(1))}
    if not tiny:
        sw.update(P=(Q(1), Q(1, 5)), Q=(Q(1, 2), Q(1)), I=(Q(2, 3), Q(1, 3)))
    for k in ([2] if tiny else (2, 11, 29)):
        v = beta * (1 - Q(1, k)) / alpha
        sw[f"D{k}"] = (1 - v, -v)
        v = gamma * (1 - Q(1, k)) / alpha
        sw[f"E{k}"] = (-v, 1 - v)
    for name, (s, w) in sw.items():
        h = 1 / (beta * s + gamma * w)
        points[name] = (s * (beta * h)**2, w * (gamma * h)**2)
    return points


def plane(points, qb, qc, qy):
    return {name: qy + u * (qb - qy) + v * (qc - qy)
            for name, (u, v) in points.items()}


def inverse(row):
    return {name: 1 / x for name, x in row.items()}


def check_protection(action, old, worlds, limit):
    for world in worlds:
        for name, z in world.items():
            err = abs(action[name] - z)
            if action[name] <= 0 or err > limit or err**2 > (old[name] - z)**2 + BUDGET**2:
                return False
    return True


def replay(beta, gamma, length, perturb=True, tiny=False, bad_delta=False):
    beta, gamma, length = map(Q, (beta, gamma, length))
    alpha, e = beta + gamma, 2 * beta * gamma
    points = example(beta, gamma, tiny)
    max_h = Q(1)
    for u, v in points.values():
        h = u / beta + v / gamma
        a, d = u / beta**2, v / gamma**2
        assert h >= 0 and max(abs(a), abs(d), abs(a-d)) <= h**2
        if a * d < 0:
            assert abs(a - d) == h**2
            max_h = max(max_h, h)
    c = Q(int(perturb)) / alpha
    if beta == gamma:
        delta = Q(1, 8) if bad_delta else 1 / (8 * max_h)
        power = 4
        excess = delta**2 / 6
    else:
        delta, power = Q(0), 3
        excess = 4 * (beta - gamma)**2 / (9 * alpha * beta**2 * gamma**2)
    x, y, t = beta * length - 1, gamma * (length + delta) - 1, 1 / length**power
    planes = [
        plane(points, 1 / x, 1 / y, t + t**4),
        plane(points, 1 / (x + 2), 1 / y - c / (gamma**2 * length**3), t),
        plane(points, 1 / x - c / (beta**2 * length**3), 1 / (y + 2), t),
    ]

    # 不用原文的基线 Y 公式，先从 A 的真近端反算。
    def y_from_abc(za, zb, zc):
        return (alpha**2 / za - beta**2 / zb - gamma**2 / zc) / e

    za0 = 1 / planes[0]["A"]
    old_y = y_from_abc(za0, x + 2, y + 2)
    old = plane(points, 1 / (x + 2), 1 / (y + 2), old_y)
    assert old_y == t + t**4 + (2 * beta**2 / (x * (x + 2)) +
                               2 * gamma**2 / (y * (y + 2))) / e
    assert old["A"] == planes[0]["A"] and old["B"] == planes[1]["B"]
    assert old["C"] == planes[2]["C"]
    bound = y_from_abc(za0 + BUDGET, x + 2 - BUDGET, y + 2 - BUDGET)
    chosen = plane(points, 1 / (x + 2 - BUDGET), 1 / (y + 2 - BUDGET), bound)
    assert chosen["A"] == 1 / (za0 + BUDGET)
    for row in planes + [old, chosen]:
        assert alpha**2 * row["A"] == beta**2 * row["B"] + gamma**2 * row["C"] + e * row["Y"]
    if min(min(row.values()) for row in planes + [old]) <= 0:
        return "nonpositive", {}
    worlds, baseline = list(map(inverse, planes)), inverse(old)
    low = {name: min(z[name] for z in worlds) for name in points}
    high = {name: max(z[name] for z in worlds) for name in points}
    assert (low["B"], high["B"], low["C"], high["C"]) == (x, x + 2, y, y + 2)
    assert low["A"] == za0 and high["Y"] == 1 / t
    assert high["Y"] - low["Y"] == t**2 / (1 + t**3)
    width = {name: high[name] - low[name] for name in points}
    assert min(width.values()) > 0
    details = {"over": sorted(k for k, w in width.items() if w > 2)}
    if tiny:
        details.update(
            delta=str(delta), E2_width=str(width["E2"]),
            D2_width=str(width["D2"]), forced_excess=str(bound - t - t**4)
        )
    if length == LENGTHS[-1]:
        max_error = abs(bound / t - 1 - excess)
        for name, (u, v) in points.items():
            if name == "Y":
                continue
            h = u / beta + v / gamma
            s = u / (beta * h)**2
            w = v / (gamma * h)**2
            a = w * (c - 4*h*s*(1 - gamma*delta))
            d = s * (c - 4*h*w*(1 + beta*delta))
            max_error = max(max_error,
                            abs((worlds[1][name] - worlds[0][name] - 2*s)*length - a),
                            abs((worlds[2][name] - worlds[0][name] - 2*w)*length - d))
        assert max_error < Q(1, 10**20)
        details["expansion_error_ceiling_times_10^24"] = -((-max_error * 10**24) // 1)
    if details["over"]:
        return "wide", details
    mid = {k: (low[k] + high[k]) / 2 for k in points}
    assert check_protection(mid, baseline, worlds, Q(1))
    if bound <= t + t**4:
        return "weak_bound", details
    radius = 1 / t - 1 / bound
    if radius <= BUDGET:
        return "small_Y_error", details
    if min(chosen.values()) <= 0 or not check_protection(inverse(chosen), baseline, worlds, radius):
        return "action_failed", details
    # T 减小后，Y 必须有 q_Y <= 1/(1/t-T)，与三处可能正确的保护端点比较。
    smaller = radius - EPS
    assert 1 / (1 / t - smaller) < y_from_abc(
        baseline["A"] + BUDGET, baseline["B"] - BUDGET, baseline["C"] - BUDGET
    )
    assert max(abs(1 / chosen[n] - z[n]) for n in points for z in worlds) == radius
    assert 1 / t == max(max(z.values()) for z in worlds + [baseline])
    return "exact", details


def naive(points):
    """朴素对照。按 Y、A、B、C 有序指定，用三角形面积直接算原判据。"""
    points = sorted(set(points))

    def signed(a, b, c):
        return a[0]*(b[1]-c[1]) + b[0]*(c[1]-a[1]) + c[0]*(a[1]-b[1])

    found = set()
    for a, b, c, y in permutations(points, 4):
        denominator = signed(y, b, c)
        if not denominator:
            continue
        p = signed(y, a, c)
        q = signed(y, b, a)
        r = signed(a, b, c)
        if min(p * denominator, q * denominator, r * denominator) <= 0:
            continue
        beta = Q(2*p, r)
        gamma = Q(1)
        if (1 + beta)**2 * p != beta**2 * denominator:
            continue
        for z in points:
            if z == y:
                continue
            u, v = Q(signed(y, z, c), denominator), Q(signed(y, b, z), denominator)
            h = u / beta + v / gamma
            if h <= 0 or max(abs(u/beta**2), abs(v), abs(u/beta**2 - v)) > h**2:
                break
        else:
            if b < c:
                found.add((a, b, c, y, beta / (beta + gamma), gamma / (beta + gamma)))
    return found


def geometry():
    counts = Counter()
    extended = []
    for points in combinations(product(range(5), repeat=2), 4):
        candidate = set(directions(points))
        assert candidate == naive(points), points
        if any(d[-2] != d[-1] for d in candidate):
            counts["unequal"] += 1
        elif candidate:
            counts["equal"] += 1
        else:
            counts["at_most_linear"] += 1

    def compare(points):
        result = set(directions(points))
        assert result == naive(points)
        return classify(points)

    for beta, gamma in WEIGHTS:
        group = example(beta, gamma)
        points = list(group.values())
        base = [group[k] for k in "ABCY"]
        changed = [(3*x + 2*y - 8, x - y + 5) for x, y in reversed(points)]
        variant = [
            compare(base), compare(points), compare(changed),
            compare(list(reversed(points)) + points[:3]),
        ]
        assert len({r["order"] for r in variant}) == 1 and variant[0]["witness"] is not None
        extended.append({"weights": [beta, gamma], "order": variant[0]["order"]})
    a0 = (Q(1, 4), Q(1, 4))
    a1 = (Q(1, 9), Q(4, 9))
    controls = {
        "triangle": list(BASE.values()),
        "square": list(BASE.values()) + [(1, 1)],
        "grid": list(product(range(3), repeat=2)),
        "line": [(i, 0) for i in range(6)],
        "equal": list(BASE.values()) + [a0],
        "unequal": list(BASE.values()) + [a1],
        "two_candidates": list(BASE.values()) + [a0, a1],
        "negative_projection": list(BASE.values()) + [a0, (-1, -1)],
        "almost_equal": list(BASE.values()) + [(a0[0] + EPS, a0[1])],
    }
    tested = {label: compare(points) for label, points in controls.items()}
    for key in ("triangle", "square", "grid", "line", "almost_equal"):
        assert tested[key]["witness"] is None
    assert tested["equal"]["order"] == "Theta(kappa^(4/3))"
    assert tested["unequal"]["order"] == "Theta(kappa^(3/2))"
    for key in ("negative_projection", "two_candidates"):
        assert all((b, c, y) != (BASE["C"], BASE["B"], BASE["Y"])
                   for _, b, c, y, _, _ in directions(controls[key]))
    return dict(all_four_of_5x5=dict(counts), extended=extended, controls=tested)


def main():
    if not __debug__:
        raise RuntimeError("需要启用断言")
    rows, small = [], []
    for perturb in (True, False):
        for beta, gamma in WEIGHTS:
            for length in LENGTHS:
                stage, details = replay(beta, gamma, length, perturb)
                rows.append({"weights": [beta, gamma], "L": length, "perturb": perturb,
                             "result": stage, **details})
                if length == LENGTHS[-1]:
                    assert stage == ("exact" if perturb else "wide")
        for length in (16, 2**17):
            stage, details = replay(1, 1, length, perturb, tiny=True)
            small.append({"L": length, "perturb": perturb, "result": stage, **details})
    stage, details = replay(1, 1, LENGTHS[-1], bad_delta=True)
    assert stage == "wide"
    summary = {
        "perturbed" if p else "unperturbed": dict(Counter(
            row["result"] for row in rows if row["perturb"] == p
        )) for p in (True, False)
    }
    report = {
        "summary": summary, "small_counterexamples": small,
        "fixed_delta_1_8": {"result": stage, **details},
        "geometry": geometry(), "cases": rows
    }
    text = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    Path(__file__).with_name("checks.json").write_text(text, encoding="utf-8", newline="\n")
    print(summary, report["geometry"]["all_four_of_5x5"])


if __name__ == "__main__":
    main()
