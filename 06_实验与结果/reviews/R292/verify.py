"""R292 的小实例分数证书。轴深单位为归一化独立半径，另注明预算变化。"""

from fractions import Fraction as Q
from itertools import combinations
import json
from pathlib import Path

from signs import audit_signs


THETA = Q(4, 3)


def radius(rows):
    """只对 theta >= 1 的候选问题使用。"""
    return max((max(col) - min(col)) / 2 for col in zip(*rows, strict=True))


def valid_action(rows, old, act, tau):
    assert min((*old, *act, *(z for row in rows for z in row))) > 0
    errors = []
    for row in rows:
        for z, b, u in zip(row, old, act, strict=True):
            assert (u - z) ** 2 <= (b - z) ** 2 + tau**2
            errors.append(abs(u - z))
    return max(errors)


def interval(x, bits=60):
    s = 2**bits
    a = int(x * s)
    assert x >= 0
    return [str(Q(a, s)), str(Q(a + 1, s))]


def test_line(n, theta):
    a = Q(1, n)

    def triple(x, y):
        x, y = Q(x), Q(y)
        z = 1 / (a / x + (1 - a) / y)
        return x, y, z

    rows = [triple(2, 2), triple(a**2, 4)]
    old = triple(2, 4)
    v = 4 * a / (4 + a - a**2)
    assert rows[1][-1] == v and radius(rows) == 1
    assert old[-1] == 4 / (1 + a)
    assert max(sum(rows, ()) + old) / min(sum(rows, ()) + old) == 4 * n**2

    def f(t):
        return (2 - t) * (4 - t) / (2 - t + 2 * a)

    lo, hi = Q(1), Q(2)
    assert f(lo) - v > lo and f(hi) - v < hi
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid) - v > mid:
            lo = mid
        else:
            hi = mid
    lower, upper = (max(t, f(theta) - v) for t in (lo, hi))
    s = min(upper, theta)
    act = triple(2 - s, 4 - s)
    assert act[-1] == f(s)
    assert valid_action(rows, old, act, theta) <= upper <= 4 - theta
    assert upper - lower <= Q(1, 2**80)
    t = lower - Q(1, 2**90)
    s = min(t, theta)
    assert 1 <= t and s < 2
    assert triple(2 - s, 4 - s)[-1] > v + t
    return {"n": n, "theta": str(theta), "R_lower": str(lower), "R_upper": str(upper)}


def test_subsets(L, extra):
    """R263 的单值 Y 三行，加一行。所有行顺序均为 A、B、C、Y。"""
    x, y, w = Q(L - 1), Q(2 * L - 1), Q(L**3)

    def row(b, c, z):
        return 9 / (1 / b + 4 / c + 4 / z), b, c, z

    rows = [
        row(x, y, w),
        row(x + 2, y, w),
        row(x, y + 2, w),
        row(x + Q(1, 2), y + Q(1, 2), w + 2 + extra),
    ]
    oldA = rows[0][0]
    old = row(x + 2, y + 2, 4 / (9 / oldA - 1 / (x + 2) - 4 / (y + 2)))
    assert [old[i] for i in range(3)] == [rows[i][i] for i in range(3)]
    assert radius(rows[:3]) == 1
    d = radius(rows)
    assert d == 1 + extra / 2
    assert min(sum(rows, ()) + old) == x
    assert max(sum(rows, ()) + old) == w + 2 + extra

    def exact(group, tau):
        assert group[:3] == rows[:3]
        assert x + 2 > tau and y + 2 > tau
        f = (9 / (oldA + tau) - 1 / (x + 2 - tau) - 4 / (y + 2 - tau)) / 4
        assert f > 1 / w
        act = row(x + 2 - tau, y + 2 - tau, 1 / f)
        assert act[0] == oldA + tau
        R = max(p[-1] for p in group) - 1 / f
        assert valid_action(group, old, act, tau) == R > 4
        assert 1 / (max(p[-1] for p in group) - (R - Q(1, 10**30))) < f
        return R

    R4 = exact(rows, THETA * d)
    R3 = exact(rows[:3], THETA)
    at_old = exact(rows[:3], THETA * d)
    assert R4 == at_old + 2 * d
    assert R3 >= at_old and R3 >= (R4 - 2 * d) / d
    out = {"L": L, "independent_radius4": str(d), "K": str((w + 2 + extra) / x),
           "shared_radius4": str(R4), "R012": str(R3), "R012_at_old_tau": str(at_old)}
    if extra:
        assert d > 1 and R3 > at_old
        return out
    assert R4 - R3 == 2
    certs = {}
    for length in (2, 3):
        for subset in combinations(range(4), length):
            group = [rows[i] for i in subset]
            assert radius(group) == 1
            if subset == (0, 1, 2):
                continue
            missing = next(i for i in range(3) if i not in subset)
            b, c = [(x + 1, y + 1), (x, y + 1), (x + 1, y)][missing]
            act = row(b, c, w + 1)
            bound = valid_action(group, old, act, THETA)
            assert bound <= THETA < R3
            certs["".join(map(str, subset))] = {"omitted": missing, "bound": str(bound)}
    assert len(certs) == 9
    return out | {"other_subsets": certs}


def extension(beta, gamma, L):
    """从六边形反求支持。用深度误差和损害双重检查完整动作。"""
    beta, gamma = Q(beta), Q(gamma)
    a = beta + gamma
    c = 1 / a
    e = 2 * beta * gamma
    assert beta != gamma or beta == gamma == 1
    tiny = Q(1, 2**18)
    hexagon = [
        (1, 1), (1, 0), (0, 1), (1, tiny), (tiny, 1),
        (1, 1 - tiny), (1 - tiny, 1), (1, Q(2, 3)), (Q(1, 4), 1),
        ((gamma + Q(1, 7)) / a, (-beta + Q(1, 7)) / a),
        ((-gamma + Q(1, 4)) / a, (beta + Q(1, 4)) / a),
        (Q(1, 3), Q(1, 3)),
    ]
    coords = []
    hlist = []
    outside = [Q(1)]
    for s, w in hexagon:
        assert max(abs(s), abs(w), abs(s - w)) <= 1
        h = 1 / (beta * s + gamma * w)
        assert h > 0
        u, v = (beta * h)**2 * s, (gamma * h)**2 * w
        assert u / beta + v / gamma == h
        coords.append((u, v))
        hlist.append(h)
        if s * w < 0 and abs(s - w) == 1:
            outside.append(h)
    coords.append((0, 0))
    assert len(set(coords)) == 13 and max(outside) == 7
    assert coords[:3] == [((beta/a)**2, (gamma/a)**2), (1, 0), (0, 1)]
    j = 3 if beta != gamma else 4
    delta = Q(0) if j == 3 else 1 / (8 * max(outside))
    x, y, t = beta * L - 1, gamma * (L + delta) - 1, Q(1, L**j)

    def inverse(b, k, z):
        return tuple(u * b + v * k + (1 - u - v) * z for u, v in coords)

    p0 = inverse(1 / x, 1 / y, t + t**4)
    p1 = inverse(1 / (x + 2), 1 / y - c / (gamma**2 * L**3), t)
    p2 = inverse(1 / x - c / (beta**2 * L**3), 1 / (y + 2), t)
    oldY = (a**2 * p0[0] - beta**2 / (x + 2) - gamma**2 / (y + 2)) / e
    pold = inverse(1 / (x + 2), 1 / (y + 2), oldY)
    assert pold[:3] == (p0[0], p1[1], p2[2])
    info = {"weights": [int(beta), int(gamma)], "L": L}
    if min(p0 + p1 + p2 + pold) <= 0:
        return info | {"status": "nonpositive_data"}
    z0, z1, z2, old = [tuple(1 / q for q in p) for p in (p0, p1, p2, pold)]
    rows = [z0, z1, z2]
    if radius(rows) > 1:
        return info | {"status": "width_exceeds_two"}
    assert radius(rows) == 1
    cols = list(zip(*rows, strict=True))
    assert all(max(col) > min(col) for col in cols)
    independent = tuple((max(col) + min(col)) / 2 for col in cols)
    assert valid_action(rows, old, independent, THETA) == 1
    f = (a**2 / (z0[0] + THETA) - beta**2 / (x + 2 - THETA)
         - gamma**2 / (y + 2 - THETA)) / e
    if f <= t + t**4:
        return info | {"status": "F_not_beyond_nearest"}
    assert f < oldY
    p = inverse(1 / (x + 2 - THETA), 1 / (y + 2 - THETA), f)
    if min(p) <= 0:
        return info | {"status": "nonpositive_action"}
    act = tuple(1 / q for q in p)
    assert act[0] == z0[0] + THETA
    errors = [max(abs(z - d) for z in col) for d, col in zip(act, cols, strict=True)]
    assert errors[:3] == [THETA] * 3
    R = 1 / t - 1 / f
    if max(errors[3:-1]) >= THETA:
        return info | {"status": "no_strict_margin"}
    if R < THETA:
        return info | {"status": "Y_not_dominant"}
    assert valid_action(rows, old, act, THETA) == R
    assert 1 / (1 / t - (R - Q(1, 10**30))) < f
    k = max(z0 + z1 + z2 + old) / min(z0 + z1 + z2 + old)
    xi = (4 * (beta - gamma)**2 / (9 * a * beta**2 * gamma**2)
          if j == 3 else delta**2 / 6)
    target = (xi / (1 + xi))**(j - 1) / max(hlist)**j
    discrepancy = abs(R**(j - 1) / k**j / target - 1)
    if L >= 2**64:
        assert discrepancy < Q(1, 2**32)
    return info | {"status": "exact_optimum", "power_constant": str(target),
                   "relative_error_interval": interval(discrepancy),
                   "minimum_extra_margin": interval(THETA - max(errors[3:-1]))}


def main():
    if not __debug__:
        raise RuntimeError("请开启断言")
    line = [test_line(n, theta) for theta in (Q(1), THETA, Q(3, 2), Q(2))
            for n in (2, 4, 16, 128, 2**16, 2**48)]
    boundary = [extension(b, g, L) for b, g in ((1, 1), (1, 3), (5, 2))
                for L in (16, 2**10, 2**24, 2**64)]
    assert all(rec["status"] == "exact_optimum" for rec in boundary if rec["L"] == 2**64)
    report = {
        "line": line, "subsets": test_subsets(64, Q(0)),
        "budget": test_subsets(64, Q(2, 64**3)),
        "extensions": boundary, "one_variable": audit_signs(),
    }
    path = Path(__file__).with_name("checks.json")
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(line)} cases on a line, {len(boundary)} extension cases, "
          f"{len(report['one_variable'])} sign tests, and two subset certificates.")


if __name__ == "__main__":
    main()
