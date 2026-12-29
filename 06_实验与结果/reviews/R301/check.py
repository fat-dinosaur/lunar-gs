"""R301。独立分数核验，原数表只用作比较。"""

import argparse
import json
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
THETA = (F(1), F(4, 3), F(3, 2), F(2))


def harmonic(a, x, y):
    # 仅在阈值函数中允许单个自变量等于零。
    assert x >= 0 and y >= 0 and x + y > 0
    return x * y / (a * y + (1 - a) * x)


def geometry(weights, row):
    assert len(row) == len(weights) + 1 and min(row) > 0
    assert 1 / row[-1] == sum(w / z for w, z in zip(weights, row))


def complete(weights, *outer):
    row = tuple(map(F, outer))
    return row + (1 / sum(w / z for w, z in zip(weights, row, strict=True)),)


def diameter(rows):
    return max(max(col) - min(col) for col in zip(*rows, strict=True))


def losses(rows, old, act, tau):
    assert min(act) > 0
    worst, slack = [], []
    for row in rows:
        err = []
        for z, b, x in zip(row, old, act, strict=True):
            err.append(abs(x - z))
            slack.append(tau**2 + (z - b)**2 - (x - z)**2)
        worst.append(max(err))
    return worst, min(slack)


def certify(weights, rows, old, act, tau):
    for row in (*rows, old, act):
        geometry(weights, row)
    midpoint = tuple((min(c) + max(c)) / 2 for c in zip(*rows, strict=True))
    err, free = losses(rows, old, midpoint, tau)
    assert free >= 0 and 2 * max(err) == diameter(rows) > 0
    err, free = losses(rows, old, act, tau)
    assert free >= 0
    return err


def bracket(passes):
    lo, hi = F(1), F(3)
    assert not passes(lo) and passes(hi)
    for _ in range(98):
        mid = (lo + hi) / 2
        if passes(mid):
            hi = mid
        else:
            lo = mid
    assert not passes(lo) and passes(hi)
    return lo, hi


def tri(a, theta, eps, switch):
    weights = (a, 1 - a)
    make = lambda x, y: complete(weights, x, y)
    rows = (make(2, 2), make(eps, 4))
    v = rows[1][-1]
    beta = (1 - a) / (1 / v - a / 2)
    old = make(2, beta if switch else 4)
    assert diameter(rows) == 2 and old[0] == rows[0][0]
    if switch:
        assert old[-1] == v
    else:
        assert old[1] == rows[1][1]
        assert v <= F(8, 17) and v == 4 * a / (4 + a - a**2)

    def passes(t):
        s = min(t, theta)
        y = 4 - (t if switch else s)
        return harmonic(a, 2 - s, y) <= v + (s if switch else t)

    lo, hi = bracket(passes)
    s = min(hi, theta)
    act = make(2 - s, 4 - (hi if switch else s))
    err = certify(weights, rows, old, act, theta)
    assert lo < max(err) <= hi <= 4 - theta
    return lo, hi


def compare_line(reference):
    expect = {(n, t) for n, t in product((2, 4, 16, 128, 65536, 2**48), THETA)}
    for entry in reference:
        n, t = entry["n"], F(entry["theta"])
        expect.remove((n, t))
        a = F(1, n)
        lo, hi = tri(a, t, a**2, False)
        old_lo, old_hi = F(entry["R_lower"]), F(entry["R_upper"])
        assert old_lo <= old_hi and lo <= old_hi and hi >= old_lo
        assert old_hi - old_lo <= F(1, 2**80)
        v = harmonic(a, a**2, 4)
        left, right = min(t, old_lo), min(t, old_hi)
        assert harmonic(a, 2 - left, 4 - left) >= v + old_lo
        assert harmonic(a, 2 - right, 4 - right) <= v + old_hi
    assert not expect
    assert F(8, 17) > F(4, 9)
    return dict(compared=len(reference), new_width="2^-97",
                v_at_half="8/17", wrong_upper="4/9")


def finite_example():
    weights = (F(1, 2), F(1, 2))
    make = lambda x, y: complete(weights, x, y)
    rows = (make(2, 2), make(F(1, 10), 4))
    old = make(2, F(4, 39))
    act = make(1, F(49, 33))
    assert old[-1] == rows[1][-1] == F(8, 41) and act[-1] == 1 + old[-1]
    err = certify(weights, rows, old, act, F(1))
    assert max(err) == F(83, 33)
    _, bad = losses(rows, make(old[1], old[0]), act, F(1))
    assert bad < 0
    return dict(rows=rows, old=old, action=act, error=err, swapped_slack=bad)


def limit(a, theta):
    c = 2 - theta
    if c * c + a * c >= 2 * a:
        value = 4 - (1 - a) * theta * c / (c - a * theta)
        assert theta <= value <= 4 - theta
        return value, value
    return bracket(lambda x: x >= 2 or (2 - x)**2 + a * (2 - x) <= 2 * a)


def fixed_cases():
    configs = list(product((F(1, k) for k in (2, 6, 10, 64)), THETA))
    configs.append((F(1, 3), F(4, 3)))
    results = []
    for a, theta in configs:
        lo, hi = tri(a, theta, F(1, 2**24), True)
        gl, gh = limit(a, theta)
        assert hi < gl and gh - lo < F(1, 1000)
        if theta == 1:
            assert gl == gh == 3
        if a == F(1, 3):
            assert gl == gh == theta
        if a == F(1, 10) and theta == F(4, 3):
            assert gl == gh == F(5, 2)
        results.append([a, theta, lo, hi, gl, gh])
    return dict(epsilon="2^-24", columns=["alpha", "theta", "R_lo", "R_hi",
                                          "G_lo", "G_hi"], rows=results)


def check_bounds():
    # (4) 两向各用真端和宽度推得的最不利界，不要求这些界能同时达到。
    count = [0, 0]
    for alpha, theta in product((F(1, k) for k in (2, 3, 6, 10, 64)),
                                (*THETA, F(11, 10), F(5, 4), F(8, 5))):
        _, target = limit(alpha, theta)
        z = min(target, theta)
        shifts = {(target, z, z), (z, target, z), (z, z, target)}
        for a, (s, t, u) in product({alpha, 1 - alpha}, shifts):
            h = lambda x, y: harmonic(a, x, y)
            grid = (F(1, 8), F(9, 8), F(3, 2), F(31, 16), F(2),
                    F(5, 2), F(3), F(4), F(8), F(100), F(10000))
            for x, y in product(grid, repeat=2):
                if x > s and y > t:
                    p, q = max(F(0), x - 2), max(F(0), y - 2)
                    low = max(h(p, q) if p and q else F(0),
                              h(x, q) - 2, h(p, y) - 2)
                    assert h(x - s, y - t) <= low + u
                    count[0] += 1
                high = min(h(x + 2, y + 2), h(x, y + 2) + 2,
                           h(x + 2, y) + 2)
                assert h(x + s, y + t) >= high - u
                count[1] += 1
    return count


def more_sites():
    def weights(sites):
        def small(x, y, z):
            return F(min(y - x, z - y), z - x)
        return min(small(*t) for t in combinations(sites, 3)), min(
            small(sites[0], y, sites[-1]) for y in sites[1:-1])
    for n in (2, 3, 10):
        assert weights(list(range(n + 1))) == (F(1, n),) * 2
    pair = weights([0, 100, 101, 201])
    assert pair == (F(1, 101), F(100, 201))
    inverse = (F(201, 4) - 100 / F(1, 10)) / 101
    assert inverse < 0
    return dict(alpha_all=pair[0], alpha_end=pair[1], inverse_201=inverse)


def deletion(extra, ref):
    # 顺序 B、C、Y、A。Y 的强制上限由逆深度关系解出。
    weights = (F(1, 9), F(4, 9), F(4, 9))
    x, y, w = map(F, (63, 127, 64**3))
    make = lambda b, c, far: complete(weights, b, c, far)
    rows = (make(x, y, w), make(x + 2, y, w), make(x, y + 2, w),
            make(x + F(1, 2), y + F(1, 2), w + 2 + extra))
    a0 = rows[0][-1]

    def forced(tau):
        b, c = x + 2 - tau, y + 2 - tau
        inverse = (9 / (a0 + tau) - 1 / b - 4 / c) / 4
        assert inverse > 1 / w and min(b, c) > 0
        return b, c, 1 / inverse, a0 + tau

    old = forced(F(0))
    assert (old[0], old[1], old[3]) == (rows[1][0], rows[2][1], rows[0][3])
    assert min(map(min, (*rows, old))) == 63
    assert max(map(max, (*rows, old))) == w + 2 + extra
    assert F(ref["K"]) == (w + 2 + extra) / 63
    record = {}
    for size in (2, 3, 4):
        for keep in combinations(range(4), size):
            key = "".join(map(str, keep))
            picked = [rows[i] for i in keep]
            radius = diameter(picked) / 2
            assert radius == (1 + extra / 2 if 3 in keep else 1)
            tau = radius * F(4, 3)
            exact = {0, 1, 2} <= set(keep)
            if exact:
                act = forced(tau)
            else:
                missing = min({0, 1, 2} - set(keep))
                act = make(x + (missing != 1), y + (missing != 2), w + 1)
            err = certify(weights, picked, old, act, tau)
            if exact:
                assert max(err) == max(row[2] for row in picked) - act[2]
                assert max(err) == F(ref["shared_radius4" if size == 4 else "R012"])
            else:
                assert max(err) <= tau
                if not extra:
                    assert max(err) == F(ref["other_subsets"][key]["bound"])
            record[key] = dict(r=radius, tau=tau, error=err,
                               kind="exact" if exact else "upper")
    assert record["0123"]["r"] == F(ref["independent_radius4"])
    old_tau = record["0123"]["tau"]
    fixed = forced(old_tau)
    err = certify(weights, rows[:3], old, fixed, old_tau)
    assert max(err) == F(ref["R012_at_old_tau"]) == w - fixed[2]
    full = max(record["0123"]["error"])
    reduced = max(record["012"]["error"])
    assert reduced > F(4, 3)
    if extra:
        assert reduced > max(err) and -60 < full / record["0123"]["r"] - reduced < -59
    else:
        assert full - reduced == 2
    return dict(sets=record, R012_at_full_tau=max(err),
                gap=full / record["0123"]["r"] - reduced)


def main():
    if not __debug__:
        raise SystemExit("请启用 assert 核验。")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    ref = json.loads((HERE.parent / "R292" / "checks.json").read_text(encoding="utf-8"))
    report = dict(line=compare_line(ref["line"]), example=finite_example(),
                  fixed=fixed_cases(), bound_checks=check_bounds(), sites=more_sites(),
                  subsets=deletion(F(0), ref["subsets"]),
                  budget=deletion(F(2, 64**3), ref["budget"]))
    data = json.dumps(report, indent=2, default=str) + "\n"
    path = HERE / "report.json"
    if args.write:
        path.write_text(data, encoding="utf-8", newline="\n")
    assert path.read_text(encoding="utf-8") == data
    print("R301 OK", report["line"]["compared"], len(report["fixed"]["rows"]),
          report["bound_checks"], len(report["subsets"]["sets"]),
          len(report["budget"]["sets"]))


if __name__ == "__main__":
    main()
