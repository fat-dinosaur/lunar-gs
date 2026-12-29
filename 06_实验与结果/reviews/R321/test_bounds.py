"""R321 独立遍历有限列联，不调用评分代码。"""

from itertools import combinations, combinations_with_replacement, product

from bounds import limits, switch_limits


def switches():
    for n in range(10):
        for m in combinations_with_replacement((-1, 0, 1), n):
            for k in range(n+1):
                values = [sum(part) for part in combinations(m, k)]
                if switch_limits(n, m.count(1), m.count(-1), k) != (min(values), max(values)):
                    raise AssertionError((m, k))


def exhaustive(n):
    # 各灯残差类别为 -1、0、1、缺失，超限当且仅当非零且非缺失。
    cells = list(product((-1, 0, 1, None), repeat=2))
    extrema = {}
    count = 0
    for pairs in combinations_with_replacement(cells, n):
        count += 1
        a, b = zip(*pairs)
        paired = [(i, j) for i, j in pairs if None not in (i, j)]
        r = sum(i != 0 and j != 0 for i, j in paired)
        gain = sum(abs(i) + abs(j) - 2 * abs(min(i, j)) for i, j in paired)
        for fixed in (None, r):
            key = tuple(a.count(i) for i in (-1, 0, 1)), tuple(b.count(i) for i in (-1, 0, 1)), len(paired), fixed
            lo, hi = extrema.get(key, (gain, gain))
            extrema[key] = min(lo, gain), max(hi, gain)
    for key, interval in extrema.items():
        actual = limits(*key)
        if interval != actual:
            raise AssertionError((key, interval, actual))
    return count, len(extrema)


def correlated_examples():
    # 符号次序为近、好、深。扰动相关结构而保持边际、二值坏独立和有符号零协方差。
    shape = ((1, -1, 0), (-1, 0, 1), (0, 1, -1))
    for k in (1, 2, 9, 99, 9999):
        base = k, 1, k*k
        n = sum(base)
        for s in ((1, -1) if k == 1 else (0, -k*k)):
            table = [[x*y + s*shape[i][j] for j, y in enumerate(base)] for i, x in enumerate(base)]
            if min(map(min, table)) < 0 or table != [list(row) for row in zip(*table)]:
                raise AssertionError("负数或不可交换")
            if [sum(row) for row in table] != [m*n for m in base]:
                raise AssertionError("边际改变")
            if sum(table[i][j] for i in (0, 2) for j in (0, 2)) != (k*k+k)**2:
                raise AssertionError("二值坏不独立")
            if sum((i-1)*(j-1)*table[i][j] for i, j in product(range(3), repeat=2)) != (k*k-k)**2:
                raise AssertionError("相关非零")
            random_bad = n*(k*k+k)
            near_bad = sum(table[i][j] for i, j in product(range(3), repeat=2) if min(i, j) != 1)
            if random_bad - near_bad != k*k-k+2*s:
                raise AssertionError("偏深占多仍反向的反例计算错误")
    if limits((1, 1, 1), (1, 1, 1), 2, 0) != (-2, 2):
        raise AssertionError("缺失反例不符")


def examples():
    # 添加相同的双偏深行，对偏深占多数且二阶相关不变的例子复核。
    for shared in (0, 1, 99):
        a = [(-1, -1), (1, 0), (0, 1)] + [(1, 1)] * shared
        b = [(1, 1), (-1, 0), (0, -1)] + [(1, 1)] * shared
        if [sorted(x) for x in zip(*a)] != [sorted(x) for x in zip(*b)]:
            raise AssertionError("边际不同")
        if sorted(i * j for i, j in a) != sorted(i * j for i, j in b):
            raise AssertionError("乘积不同")
        for pairs, delta in [(a, 1), (b, -1)]:
            gain = sum(abs(i) + abs(j) - 2 * abs(min(i, j)) for i, j in pairs)
            if gain != 2 * delta:
                raise AssertionError("反例方向不符")
    for key in (((1, 0, 0), (2, 0, 0), 2), ((0, 1, 0), (1, 0, 0), 1, 1)):
        try:
            limits(*key)
        except ValueError:
            continue
        raise AssertionError("未拒绝不相容输入")


if __name__ == "__main__":
    switches()
    correlated_examples()
    examples()
    for n in range(1, 7):
        print(n, *exhaustive(n))
