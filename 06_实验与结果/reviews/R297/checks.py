"""Algebra only. No images, generator or scene labels."""
import numpy as np

from model import D, segments, stereo, license_move


def check():
    # Deterministic, non-image test of two-ray profile minima.
    i, x, d = np.indices((2, 40, len(D)))
    v = np.mod(i*11 + x*13 + d*7, 31) / 157.
    rel = np.minimum(v - v.min(axis=-1, keepdims=True), .08)
    for s in (-1, 1):
        a, b = segments(v, s)
        va, vb = stereo.margins(v, s)
        assert np.all(a >= va-1.e-14) and np.all(b >= vb-1.e-14)
        for row in range(2):
            for u in range(40):
                for k, depth in enumerate(D):
                    t = u + s * depth
                    if t < 0 or t > 39:
                        assert a[row, u, k] == 0. and b[row, u, k] == .08
                        continue
                    left = int(t)
                    right = int(np.ceil(t))
                    for dest, eligible in ((a, lambda j: abs(j-k) <= 1), (b, lambda j: j >= k+2)):
                        values = [float(rel[row, left, j] + rel[row, right, l])/2
                                  for j in range(len(D)) if eligible(j)
                                  for l in range(max(0, j-1), min(len(D), j+2)) if eligible(l)]
                        assert abs(dest[row, u, k] - min(values, default=.08)) < 1.e-13

    h = np.array([[8, 8, 8, 8]])
    q = np.array([[12, 12, 4, 4]])
    cost = np.full((2, 1, 4, len(D)), .06)
    cost[:, :, :, 12] = .01
    cost[0, 0, 1, 8] = .01
    cost[:, 0, 2, 8] = .01
    v = np.zeros_like(cost)
    assert license_move(h, q, cost, v, v, "main").tolist() == [[12, 8, 8, 4]]
    assert license_move(h, q, cost, v, v, "far").tolist() == [[8, 8, 8, 4]]
    print("Two-ray exhaustive minima and license logic OK")


if __name__ == "__main__":
    check()
