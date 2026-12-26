"""同一子集上两组中位数之差的极值。只做审查，不提供预测。"""
from itertools import combinations, product

import numpy as np


class Paired:
    """a,b 成对，目标 max_S med(a_S)-med(b_S)。"""

    def __init__(self, a, b):
        self.a, self.b = a, b = np.asarray(a, float), np.asarray(b, float)
        if a.ndim != 1 or b.shape != a.shape or not len(a) or not np.isfinite([a,b]).all():
            raise ValueError("invalid inputs")
        self.n = len(a)
        self.ia, self.ib = np.argsort(-a), np.argsort(b)
        self.A, self.B = a[self.ia], b[self.ib]
        self.i, self.j = i, j = np.triu_indices(self.n, 1)
        self.al, self.ah = np.minimum(a[i], a[j]), np.maximum(a[i], a[j])
        self.bl, self.bh = np.minimum(b[i], b[j]), np.maximum(b[i], b[j])

    def fixed(self, k):
        """返回精确最优值、一个共同掩膜见证，以及允许两套掩膜的松界。"""
        if not 1 <= k <= self.n:
            raise ValueError("invalid k")
        h, odd = divmod(k, 2)
        if odd:
            score = np.minimum(self.a, self.A[h]) - np.maximum(self.b, self.B[h])
            anchors = [score.argmax()]
        else:
            score = ((np.minimum(self.ah, self.A[h-1]) + np.minimum(self.al, self.A[h]))
                     - (np.maximum(self.bl, self.B[h-1]) + np.maximum(self.bh, self.B[h]))) / 2
            best = score.argmax()
            anchors = [self.i[best], self.j[best]]
        chosen = set(anchors)
        for order in (self.ia, self.ib):
            outside = [i for i in order if i not in anchors]
            chosen.update(outside[:h-1+odd])
        chosen.update([i for i in range(self.n) if i not in chosen][:k-len(chosen)])
        s = sorted(chosen)
        val = float(np.median(self.a[s])-np.median(self.b[s]))
        loose = float(np.median(self.A[:k])-np.median(self.B[:k]))
        if len(s) != k or abs(val-score.max()) > 1e-12 or val > loose + 1e-12:
            raise ArithmeticError("anchor construction failed")
        return val, s, loose

    def atleast(self, k):
        val = self.fixed(k)
        if k < self.n and not k % 2:
            val = max(val, self.fixed(k+1), key=lambda r:r[0])
        return val


def zone_data(target, lo, hi, rim):
    return (Paired(hi[rim], target[rim]), Paired(target[~rim], lo[~rim]))


def curve(p, minimum_k):
    """k 以原设计区为分母确定下限。可用区 n 只作为个数的上限。"""
    overall, prev = -np.inf, -np.inf
    for k in range(p.n, minimum_k-1, -1):
        v, _, loose = p.fixed(k)
        overall = max(overall, v)
        peak, key = (prev, k+1) if not k%2 and prev > v else (v, k)
        prev = v
        if abs(peak-overall) > 1e-12:
            raise ArithmeticError("parity bound")
        yield dict(n=p.n,k=k,fixed_m=v,at_least_m=peak,attained_k=key,relaxed_m=loose)


def brute(a, b):
    n = len(a)
    vals = []
    for k in range(1, n+1):
        sets = np.array(list(combinations(range(n), k)))
        vals.append(float(np.max(np.median(a[sets], axis=1)-np.median(b[sets], axis=1))))
    return vals


def verify():
    rng = np.random.default_rng(4004)
    checks = 0
    tie_cases = 0
    # 穷举小型二元数组，再枚举带并列项和连续值的较大随机数组的所有子集。
    def check(a, b):
        p = Paired(a, b)
        ref = brute(a, b)
        for k in range(1, len(a)+1):
            for actual, expected in ((p.fixed(k)[0], ref[k-1]),
                                     (p.atleast(k)[0], max(ref[k-1:]))):
                if abs(actual-expected) > 1e-12:
                    raise ArithmeticError((a, b, k, actual, expected))
        return len(a)

    for n in range(1, 6):
        for row in product(range(2), repeat=2*n):
            checks += check(np.array(row[:n]), np.array(row[n:]))
            tie_cases += 1
    for n in range(2, 12):
        for i in range(40):
            a, b = (rng.normal(size=(2,n)) if i%2 else rng.integers(-3,4,(2,n)))
            checks += check(a, b)
    # 只取最少数量并非总是最优。
    p = Paired([0,0,0,2,2,2,2], [0,0,0,0,2,2,2])
    assert p.fixed(6)[0] == 1 and p.atleast(6)[0] == 2
    print("pairs", tie_cases+400, "exact-k and at-least-k checks each", checks)


if __name__ == "__main__":
    verify()
