"""Post-hoc band-limited baseline for the matched affine example only."""
from itertools import product
import numpy as np

from sampling import C, H, S, Q, PIX, ref
from oblique import Stencil, stats


def main():
    index = np.arange(-18, 19)
    u, v = np.meshgrid(index * H, index * H)
    p = np.stack([C*u, v], axis=-1)
    dp = np.broadcast_to([-S, 0.], p.shape)
    material = .5 + (.30 * np.cos(6 * u) - .18 * np.cos(2 * u)) * np.cos(.8 * v)
    z, w = np.polynomial.legendre.leggauss(3)
    margin = np.inf
    for n in [40, 80, 120]:
        omega, coeff = np.polynomial.legendre.leggauss(n)
        omega *= np.pi
        coeff *= .5 * np.exp(-.5 * (.75 * omega)**2)
        for span in [None, 3, 5, 8, 12, 17]:
            response = np.zeros((2, len(Q)))
            negative = 0.
            used = 0
            for r, center in enumerate(Q):
                for i, j in product(range(3), repeat=2):
                    q = center + .5 * PIX * z[[i, j]]
                    def diff(a):
                        return np.stack([a[18, 19] - a[18, 17], a[19, 18] - a[17, 18]], axis=-1) / 2
                    # Estimate local coordinates from projected lattice columns.
                    A, dA = diff(p), diff(dp)
                    x = np.linalg.solve(A, q - p[18, 18])
                    dx = np.linalg.solve(A, -dp[18, 18] - dA @ x)
                    phase = (index[:, None] - x)[..., None] * omega
                    g = np.cos(phase) @ coeff
                    dg = (np.sin(phase) @ (omega * coeff)) * dx
                    if span is None:
                        margin = min(margin, np.min(abs(np.linalg.norm((p - q) / H, axis=-1) - 6)))
                        rows, cols = Stencil(p, dp, q, H).index
                    else:
                        rows, cols = np.nonzero((np.abs(u) <= span * H) & (np.abs(v) <= span * H))
                    used = max(used, len(cols))
                    vals = g[rows, 1] * g[cols, 0]
                    deriv = g[rows, 1] * dg[cols, 0] + dg[rows, 1] * g[cols, 0]
                    norm = vals / vals.sum()
                    dnorm = (deriv - norm * deriv.sum()) / vals.sum()
                    negative = max(negative, np.maximum(-norm, 0).sum())
                    response[:, r] += .25 * w[i] * w[j] * (np.stack((norm, dnorm)) @ material[rows, cols])
            d = stats(response, lambda t: ref("both", t))
            if span is None:
                assert d["opposite"] == 0 and .0094 < d["update"] < .0095
            print(n, span, "nodes/negative/J0/flip/step", used, *(f"{a:.10g}" for a in
                  (negative, response[1, 0], d["opposite"], d["update"])))


    print("minimum normalized radius margin", margin)
    assert margin > 0


if __name__ == "__main__":
    main()
