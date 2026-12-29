"""Post-score lower bounds. Only errors and counts are returned, never estimates."""
from itertools import combinations
import numpy as np

from pipeline import ARMS, CACHE, CROP, inputs, write
from transfer import method


def need(c, e, r):
    """On one-eye sites, how many extra cross labels must beat the short list?"""
    assert np.all(c >= e)
    gap = c.sum() - r.sum()
    k = max(0, int((c > 1.).sum() - (r > 1.).sum()))
    g = c-e
    fix = (c > 1.) & (e <= 1.)

    def prefix(a):
        return np.r_[0., np.cumsum(np.sort(a)[::-1])]

    a, b = prefix(g[fix]), prefix(g[~fix & (g > 0.)])
    # For j corrections, take the largest j savings among correctable sites
    # and then the largest non-crossing savings until the sum constraint holds.
    choices = []
    for j in range(k, len(a)):
        m = int(np.searchsorted(b, gap-a[j]))
        if m < len(b):
            choices.append((j+m, j, m))
    result = min(choices, default=(None, None, None))
    n = result[0]
    if n:
        def gain(size):
            return max((a[j]+b[size-j] for j in range(k, min(size+1, len(a)))
                        if size-j < len(b)), default=-np.inf)
        assert gain(n-1) < gap <= gain(n)
    return dict(one_n=len(c), base_bad=(c > 1.).sum(), base_px=c.mean(),
                target_bad=(r > 1.).sum(), target_px=r.mean(), shortfall_px=gap,
                min_for_bad=k, min_for_both=n, crossing=result[1], noncrossing=result[2])


def small_test():
    """Exhaustive arithmetic checks, no additional scene."""
    c = np.array([2.5, .5, 3., 4., 1.7, 1.4, .7, .7])
    e = np.array([1., .2, 1.5, .1, .5, 1.3, .1, .7])
    for count in range(9):
        for value in (1.1, 2.1, 3.1, 4.1):
            r = np.full(8, .13)
            r[:count] = value
            bound = need(c, e, r)["min_for_both"]
            valid = []
            for n in range(9):
                for take in combinations(range(8), n):
                    x = c.copy()
                    x[list(take)] = e[list(take)]
                    if (x > 1.).sum() <= (r > 1.).sum() and x.sum() <= r.sum():
                        valid.append(n)
            assert bound == min(valid, default=None)


def main():
    small_test()
    tables = {}
    for group, i, _, _, truth in inputs():
        one = truth["visible"].sum(0)[CROP] == 1
        d = truth["disparity"][CROP][one]
        with np.load(CACHE / group / f"{i}.npz") as f:
            support = method._labels(f["witness"])[one]
            e = abs(support-d[:, None]).min(-1)
            r = abs(f["reverse"][CROP][one]-d)
            for name, arms in (("three", ("witness", "main", "rival")), ("all", ("witness", *ARMS))):
                c = np.minimum.reduce([abs(f[a][CROP][one]-d) for a in arms])
                tables.setdefault((group, name), []).append(np.stack([c, e, r]))
    rows = [dict(group=j, family=k, **need(*np.concatenate(parts, axis=1)))
            for (j, k), parts in tables.items()]
    for row in rows:
        print(row)
    write("capacity.csv", rows)


if __name__ == "__main__":
    main()
