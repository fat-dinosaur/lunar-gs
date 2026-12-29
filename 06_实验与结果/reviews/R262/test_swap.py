"""Small scalar cross-check of missing neighbors, median replacement and rotation."""
from itertools import product
from statistics import median
from freeze import check, intervention, np


def test():
    p, k, h, far = [], [], [], []
    for bit in product((0, 1), repeat=8):
        for cutoff in (0, 4, 8):
            alive = np.array([1, *bit])
            j = np.arange(9)
            p.append(10. + j*j)
            k.append(alive / (1 + j))
            h.append(alive * (1. + 3*j))
            far.append((j > cutoff) & (alive > 0))
    p, k, h, far = map(np.array, (p, k, h, far))
    output = intervention(p, k, h, far)
    for i in range(len(p)):
        outer = [n for n in range(1, 9) if k[i, n] > 0]
        m = len(outer)
        full = [0] + outer
        a = k[i, 0] * h[i, 0] / sum(k[i, n]*h[i, n] for n in full)

        def mix(ids, powers):
            pairs = [(p[i, n], k[i, n] * val) for n, val in zip(ids, powers, strict=True)]
            return sum(x*w for x, w in pairs) / sum(w for _, w in pairs)

        def fixed(weights):
            return a*p[i, 0] + (1.-a)*mix(outer, weights) if m else p[i, 0]

        med = median(h[i, n] for n in full if not far[i, n])
        new = [med if far[i, n] else h[i, n] for n in full]
        expect = dict(M=fixed(new[1:]), U=mix(full, new), H=fixed([1.]*m),
                      IW=mix(full, [1.]*(m+1)), IS=mix(full, h[i, full]), IQ=p[i, 0])
        shifts = range(1, m) if m >= 2 else [0]
        expect["shifts"] = len(shifts)
        for key, val in expect.items():
            check(abs(output[key][i] - val) < 1e-11, key)
        for slot, step in enumerate(shifts):
            ids = outer[step:] + outer[:step]
            check(abs(output["P"][i, slot] - fixed(h[i, ids])) < 1e-11, "P")
    print(len(p), "scalar checks passed")


if __name__ == "__main__":
    test()
