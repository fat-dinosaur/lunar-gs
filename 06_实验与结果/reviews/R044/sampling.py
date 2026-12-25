"""Matched-kernel extension: low and high frequency components and fixed physical blur."""
from itertools import product
import numpy as np

from oblique import H, PIX, Q, TRUE, exact, trig, stats, Stencil

ANGLE = 20
C, S = trig(ANGLE)
NAMES = ["both", "hi", "lo"]
AMPLITUDES = np.array([[.30, -.18], [.30, 0.], [0., -.18]])


def ref(name, t, n=None):
    a, b = AMPLITUDES[NAMES.index(name)]
    terms = (.5 * np.array([a, a, b, b]), np.array([6., 6., 2., 2.]),
             np.array([.8, -.8, .8, -.8]), np.full(4, np.pi / 2), .5)
    return exact(name, ANGLE, None, t, n, terms=terms)


def kernels(h, n, t=0.):
    factor = H / h
    std = .75 * factor
    limit = int(12 * factor)
    axis = np.arange(-limit, limit + 1) * h
    u, v = np.meshgrid(axis, axis)
    p = np.stack([C * u - S * t, v], axis=-1)
    dp = np.broadcast_to([-S, 0.], p.shape)
    z, w = np.polynomial.legendre.leggauss(n)
    z *= .5 * PIX
    basis = np.stack([np.cos(6 * u), np.cos(2 * u)], axis=-1) * np.cos(.8 * v[..., None])
    material = .5 + basis @ AMPLITUDES.T
    pos = np.zeros((2, len(Q), 3))
    worst, residual, smallest = 0., 0., 1.
    for r, q in enumerate(Q):
        for i, j in product(range(n), repeat=2):
            f = Stencil(p, dp, q + z[[i, j]], h, a=std**2, radius=6 * factor).fit()
            pos[:, r, :] += .25 * w[i] * w[j] * (np.stack([f.w, f.dw]) @ material[f.index])
            worst = max(worst, f.condition)
            residual = max(residual, f.residual)
            smallest = min(smallest, min(f.w))
    return pos, (worst, residual, smallest)


def main():
    print("max relative frequencies", 6 * H / np.pi, 6 * PIX / (C * np.pi))
    for name in NAMES:
        print(name, "continuous truth J", ref(name, 0.)[1])
    for h, n in [(H, 3), (H, 9), (H, 13), (H/2, 3), (H/2, 9), (H/4, 3), (H/4, 9)]:
        pos, checks = kernels(h, n)
        print("h n", h, n, "condition/residual/min", *(f"{t:.8g}" for t in checks))
        for i, name in enumerate(NAMES):
            estimate = pos[:, :, i]
            d = stats(estimate, lambda t: ref(name, t))
            common = stats(estimate, lambda t: ref(name, t, n))
            print(name, "first J", f"{estimate[1, 0]:.10g}", "cos/flip/bias/step/step_GL/loss0/loss_step/loss_small",
                  *(f"{t:.10g}" for t in [d["cosine"], d["opposite"], d["bias"], d["update"],
                                           common["update"], d["loss0"], d["loss_step"], d["loss_small"]]))
            expect_flip = i == 0 and h == H
            assert d["opposite"] == common["opposite"] == (8 if expect_flip else 0)
            assert (d["update"] < 0) == (common["update"] < 0) == expect_flip
            if i == 0 and h == H and n == 3:
                print("J positive", estimate[1], "J matching GL", ref(name, 0., n)[1])
                print("I positive", estimate[0], "I truth", ref(name, 0.)[0])
                y = ref(name, TRUE)[0]
                shifted = kernels(h, n, t=np.sign(d["update"]) * .001 * H)[0]
                actual = .5 * np.mean((shifted[0, :, 0] - y)**2)
                assert actual < d["model0"] and d["loss_small"] > d["loss0"]
                print("actual model loss at 0 and small", d["model0"], actual)
                print("truth at positive small", .5 * np.mean((ref(name, .001 * H)[0] - y)**2))
                print("oracle step", stats(ref(name, 0.), lambda t: ref(name, t))["update"])


if __name__ == "__main__":
    main()
