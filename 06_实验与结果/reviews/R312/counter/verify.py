"""R312 人工反例。只读确定性内置参数，不写文件。"""

import json
from fractions import Fraction as Q
from statistics import median


F = 288  # m px，人工常数
NEAR, FAR = 128, 64
ZERO = Q(0)
HALF = Q(1, 2)


def depth(d):
    assert d > 0
    return Q(F, 1) / d


def mean(seq):
    return sum(seq, ZERO) / len(seq)


def variance(seq):
    return mean([v * v for v in seq]) - mean(seq) ** 2


def mm(z):
    return round(float(1000 * z), 9)


def mix(a, b, m, w):
    assert abs(a - b) <= 4 and abs(m) <= 4 and 0 <= w <= 1
    return w * (a - HALF * m) + (1 - w) * (b + HALF * m)


def left(scene, j, x, y):
    # 返回亮度开方后的公共倍数。原 12 位整数强度为 c*c。
    if scene == "stripe":
        amplitude = 16 if (x - 4 * j) % 8 == 0 else 1
        c = 32 + (-1) ** (y % 2) * amplitude
    else:
        period = {"unique_pair": 3, "ambiguous": 8}[scene]
        c = (j + 1) * (16 + x % period)
    assert 0 < c * c <= 4095
    return c


def patches(scene, j, x, y, d, true_d):
    # 右眼的原生照片 R(v,y)=L(v+true_d,y)，先生成照片再对 d 线性采样。
    a, b = [], []
    for row in range(y - 4, y + 5):
        for col in range(x - 4, x + 5):
            rx = col - d
            k = rx // 1
            frac = rx - k
            assert k >= 0 and row >= 0
            a.append(left(scene, j, col, row))
            value = ((1 - frac) * left(scene, j, k + true_d, row)
                     + frac * left(scene, j, k + 1 + true_d, row))
            b.append(value)
    return a, b


def photo_cost(scene, x, d, true_d):
    total = ZERO
    for j in (0, 1):
        a, b = patches(scene, j, x, 32, d, true_d)
        total += variance([u - v for u, v in zip(a, b)])
    return total


def high_and_control():
    raw = [(NEAR, FAR) if i % 2 == 0 else (FAR, NEAR) for i in range(7)]
    changed = [raw[0][::-1], *raw[1:]]

    def block(pairs):
        delta = [a - b for a, b in pairs]
        assert all(abs(d) > 4 for d in delta)
        sign = median(delta)
        assert sign != 0
        return [pair[int(sign < 0)] for pair in pairs]

    def bad(out, true_d):
        return sum(abs(depth(d) - depth(true_d)) > 1 for d in out)

    one = block(raw)
    two = block(changed)
    assert one == [a for a, b in raw] and two == [b for a, b in changed]
    assert all(a != b for a, b in zip(one[1:], two[1:]))
    assert bad(one, NEAR) == 3 and bad(two, NEAR) == 3
    tests = []
    for scene in ("unique_pair", "ambiguous"):
        for truth in (NEAR, FAR):
            chosen = []
            for i, pair in enumerate(raw):
                scores = [photo_cost(scene, 192 + i, d, truth) for d in pair]
                assert scores[pair.index(truth)] == 0
                assert max(scores) == (10 if scene == "unique_pair" else 0)
                chosen.append(pair[int(scores[1] < scores[0])])
            assert chosen == ([truth] * 7 if scene == "unique_pair" else one)
            tests.append({"texture": scene, "true_px": truth,
                          "block_gt_1m": bad(one, truth), "photo_gt_1m": bad(chosen, truth)})
    gap = depth(FAR) - depth(NEAR)
    assert gap > 2 and (NEAR - FAR) % 8 == 0
    return {"pixels": len(raw), "unchanged_inputs_switched": 6,
            "depth_gap_m": str(gap), "tests": tests, "two_world_minimax_m": str(gap / 2)}


def transition():
    # 低差侧两校正候选均为 130；最近大差块选第一灯。
    plain = mix(132, 128, 4, HALF)
    assert plain == mix(132, 128, 4, ZERO) == mix(132, 128, 4, Q(1)) == 130
    records = []
    for s in (1, 2, 3, 4):
        t = Q(5 - s, 5)
        d = t * 132 + (1 - t) * plain
        assert 128 < plain < d < 132 and depth(132) < depth(d) < depth(plain) < depth(128)
        records.append({"distance_px": s, "out_px": str(d),
                        "err_to_128_mm": mm(depth(128) - depth(d)),
                        "err_to_132_mm": mm(depth(d) - depth(132))})
    same = mix(128, 128, 4, Q(1))
    assert same == 126
    return {"plain_px": str(plain), "plain_err_to_128_mm": mm(depth(128) - depth(plain)),
            "plain_err_to_132_mm": mm(depth(plain) - depth(132)), "smooth": records,
            "equal_raw_out_px": str(same), "equal_raw_err_mm": mm(depth(same) - depth(128))}


def address():
    def plane(x):
        return 128 + HALF * x

    raw = [(plane(x), plane(x + 1)) for x in range(64)]
    m = median([a - b for a, b in raw] * 64)
    assert m == -HALF
    err = []
    for x, (a, b) in enumerate(raw):
        d = mix(a, b, m, ZERO)
        assert d == mix(a, b, m, Q(1)) == plane(x + HALF)
        assert a == d - Q(1, 4) and b == d + Q(1, 4)
        err.append(depth(a) - depth(d))
    assert min(err) > 0
    return {"median_px": str(m), "registered_symmetric_error_mm": 0,
            "translated_at_first_address_max_mm": mm(max(err)),
            "translated_at_first_address_min_mm": mm(min(err))}


def weight(x, y, a, b):
    energies = []
    for j, d in enumerate((a, b)):
        u, v = patches("stripe", j, x, y, d, NEAR)
        energies.append(min(variance(u), variance(v)))
    assert min(energies) > 0
    return energies[0] / sum(energies)


def fine_shape():
    offsets = [Q(1, 4) if 20 <= y < 36 else ZERO for y in range(64)]
    m = median([2 * offset for offset in offsets] * 64)
    assert m == 0
    # 照片按列周期 8；纵向奇偶翻转不改变方差。块的左上地址 (192,64)。
    lookup = {}
    for offset in sorted(set(offsets)):
        a, b = NEAR + offset, NEAR - offset
        weights = [weight(192 + i, 64, a, b) for i in range(8)]
        for i, w in enumerate(weights):
            assert w == weight(200 + i, 65, a, b)
        lookup[offset] = weights
    metrics = {}
    for label, active_only in (("all", False), ("biased_rows", True)):
        results = {}
        for method in ("lamp0", "lamp1", "fused"):
            errors, h4 = [], []
            for offset in offsets:
                if active_only and not offset:
                    continue
                a, b = NEAR + offset, NEAR - offset
                row = []
                for x in range(64):
                    w = lookup[offset][x % 8]
                    d = {"lamp0": a, "lamp1": b, "fused": mix(a, b, m, w)}[method]
                    row.append(depth(d) - depth(NEAR))
                errors.extend(abs(v) for v in row)
                h4.extend(abs(v - u) for u, v in zip(row, row[4:]))
            assert (len(errors), len(h4)) == ((1024, 960) if active_only else (4096, 3840))
            results[method] = mean(errors), mean(h4)
        for raw in ("lamp0", "lamp1"):
            assert 0 < results["fused"][0] < results[raw][0]
            assert results["fused"][1] > results[raw][1] == 0
        metrics[label] = {"points": len(errors), "pairs": len(h4),
                          "methods": {k: {"mae_mm": mm(v[0]), "h4_mm": mm(v[1])}
                                      for k, v in results.items()}}
    metrics["w0_biased_phases"] = [str(w) for w in lookup[Q(1, 4)]]
    return metrics


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请启用断言")
    result = {"block_and_control": high_and_control(), "transition": transition(),
              "address": address(), "shape": fine_shape()}
    print(json.dumps(result, indent=2, allow_nan=False))
