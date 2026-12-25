"""Nine registered formulas in the matched stress case; exact linear response interval."""
from itertools import product
import numpy as np

from sampling import C, H, S, Q, PIX, ref
from oblique import Stencil, stats
from camera import Controls
from moment import MODES
from reference import full_entropy, EPS


def main():
    axis = np.arange(-18, 19) * H
    u, v = np.meshgrid(axis, axis)
    grid = np.stack([u, v], axis=-1)
    p = np.stack([C*u, v], axis=-1)
    dp = np.broadcast_to([-S, 0.], p.shape)
    J = np.broadcast_to(np.diag([C, 1.]), grid.shape + (2,))
    controls = Controls(grid, (p, dp, J, np.zeros_like(J)), H)
    material = .5 + (.30 * np.cos(6 * u) - .18 * np.cos(2 * u)) * np.cos(.8 * v)
    nodes, weights = np.polynomial.legendre.leggauss(3)
    modes = [*MODES, "ellipse", "spline", "ray"]
    response = {m: np.zeros((2, len(Q))) for m in modes}
    worst = np.zeros(2)
    for r, center in enumerate(Q):
        for i, j in product(range(3), repeat=2):
            q = center + .5 * PIX * nodes[[i, j]]
            area = .25 * weights[i] * weights[j]
            stencil = Stencil(p, dp, q, H)
            # Pull the query back to the plane for the oracle controls only.
            fits = dict(controls.evaluate(q, q/[C, 1.], np.array([S/C, 0.])))
            fits.update({m: stencil.fit(m) for m in MODES})
            for m in modes:
                response[m][:, r] += area * np.array(fits[m].apply(material))
            ix, w, dw, _, _ = full_entropy(p + 1j * EPS * dp, q, H)
            other = np.stack((w, dw)) @ material[ix]
            worst = np.maximum(worst, np.abs(other - fits["positive"].apply(material)))
    print("positive complex max V/J", worst)
    assert max(worst) < 1.e-10
    for m in modes:
        d = stats(response[m], lambda t: ref("both", t))
        assert d["opposite"] == 8 and d["update"] < 0
        print(m, "J0/flip/cos/step", *(f"{x:.10g}" for x in
              (response[m][1, 0], d["opposite"], d["cosine"], d["update"])))
    # Fix the high mode at .30. Vary the absolute coefficient of the low mode.
    # Compare per-pixel zero crossings to show that the reversal survives a band.
    from sampling import kernels
    pos, _ = kernels(H, 3)
    exact_zero = -.18 * ref("hi", 0.)[1] / ref("lo", 0.)[1]
    fit_zero = -.18 * pos[1, :, 1] / pos[1, :, 2]
    lo, hi = max(exact_zero), min(fit_zero)
    assert lo < .18 < hi
    print("low mode amplitude bounds", lo, hi, "physical admissibility caps at .20")


if __name__ == "__main__":
    main()
