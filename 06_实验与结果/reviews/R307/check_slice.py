"""R307。人工有理例，枚举三世界差的四维多面体顶点，无文件输入输出。"""

from fractions import Fraction as F
from itertools import combinations, product


def minor(rows, i, j):
    """删掉行 i 和列 j 的 3×3 行列式。"""
    (a, b, c), (d, e, f), (g, h, k) = (
        r[:j] + r[j + 1:] for n, r in enumerate(rows) if n != i
    )
    return a * (e*k - f*h) - b * (d*k - f*g) + c * (d*h - e*g)


def oriented(u, columns, h):
    """地址 j/n。消去第三世界，另两世界为 A0+A1*j 和 B0+B1*j。"""
    n = columns[-1]
    assert columns[0] == 0 and 0 < h < n and h in columns
    assert tuple(sorted(set(columns))) == columns
    w = {j: (n*u.denominator + u.numerator*j)**2 for j in columns}
    # 先将分母清去。每个地址要检查三条双侧差约束。
    strips = []
    for j in columns:
        for row in ((1, j, 0, 0), (0, 0, 1, j), (1, j, -1, -j)):
            strips.append((row, w[j]))
    best = F(0)
    for four in combinations(strips, 4):
        rows, width = zip(*four)
        cof = [[(-1)**(i+j)*minor(rows, i, j) for j in range(4)] for i in range(4)]
        det = sum(a*b for a, b in zip(rows[0], cof[0]))
        if not det:
            continue
        # 多面体中心对称，目标取绝对值，第一条活跃面的符号可固定为正。
        for signs in product((-1, 1), repeat=3):
            rhs = [a*b for a, b in zip((1,) + signs, width)]
            a, b, c, d = [sum(rhs[i]*cof[i][j] for i in range(4)) for j in range(4)]
            for j in columns:
                x, y = a + b*j, c + d*j
                if max(abs(x), abs(y), abs(x-y)) > abs(det)*w[j]:
                    break
            else:
                best = max(best, abs(F((n-h)*a + h*(c+n*d), det)))
    return 2*best/((n-h)*w[0] + h*w[n] + n*w[h])


def formula(u, columns, h):
    n = columns[-1]
    t = F(h, n)
    w = lambda x: (1 + u*x)**2
    c = min(w(F(j, n))/F(j, n) for j in columns if j >= h)
    return 2*(1-t+t*c)/(1-t+w(t)+t*w(1))


def run():
    cases = [
        (F(0), (0, 1, 2), 1),
        (F(1, 2), (0, 1, 2, 3, 4, 5), 2),
        (F(1), (0, 1, 2, 3), 1),
        (F(6, 5), (0, 1, 2, 3), 1),
        (F(13, 10), (0, 1, 2, 3), 1),
        (F(2), (0, 1, 4), 1),
        (F(2), (0, 1, 2, 3, 4), 1),
        (F(3, 2), (0, 8, 9, 12), 9),
        (F(9), (0, 1, 2), 1),
    ]
    for u, columns, h in cases:
        actual, bound = oriented(u, columns, h), formula(u, columns, h)
        assert actual <= bound and max(1, actual) == max(1, bound)
        print(u, columns, h, actual, bound)
    print("OK", len(cases))


if __name__ == "__main__":
    run()
