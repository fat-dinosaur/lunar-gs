"""Screen-space quadrature for a normalized PSF and optional square aperture."""
from dataclasses import dataclass

import numpy as np

__all__ = ["fit", "METHODS", "Rejected", "Kernel"]
METHODS = ("positive2", "positive3", "positive5", "signed2", "signed3", "signed5")


class Rejected(ValueError):
    """Unsupported inputs, unavailable support or failed numerical diagnostics."""


@dataclass(frozen=True)
class Kernel:
    index: tuple[np.ndarray, np.ndarray]
    w: np.ndarray
    dw: np.ndarray
    residual: float
    condition: float
    steps: int
    tangent_residual: float
    scaled_condition: float

    def apply(self, samples):
        """Return brightness and its JVP for fixed, finite material samples."""
        vals = np.asarray(samples, dtype=float)[self.index]
        if vals.shape != self.w.shape or not np.isfinite(vals).all():
            raise Rejected("nonfinite or nonscalar active samples")
        base = vals[np.argmax(self.w)]
        delta = vals-base
        return float(base+self.w@delta), float(self.dw@delta)


def fit(P, dP, q, h, *, area: bool, method: str) -> Kernel:
    """Compute geometry-only weights at fixed q and their dP directional derivative.

    P, dP: (rows, columns, 2), screen x then y. h is a positive scalar.
    area=False: Gaussian PSF. True: same PSF plus a normalized 0.9h square.
    See API.md for the support contract and exact meaning of the diagnostics.
    """
    from ._core import solve
    return solve(P, dP, q, h, area=area, method=method)
