"""E025 nominal noise factor L. Last axes are row South and column East."""
import numpy as np

__all__ = ["factor"]


def _axis(a, axis):
    out = 16.0*a
    out += 6.0*(np.roll(a, -1, axis) + np.roll(a, 1, axis))
    out += np.roll(a, -2, axis) + np.roll(a, 2, axis)
    return out


def factor(z):
    """Apply the self-adjoint square root, not the covariance, independently to each grid.

    Accept float64 arrays of shape (..., 65, 65). One axis uses [1,6,16,6,1]
    with wrap-around, sum of squares 330. For white unit variance input the
    two-axis result has standard deviation 0.65 m at every pixel.
    """
    a = np.asarray(z)
    if a.ndim < 2 or a.shape[-2:] != (65, 65):
        raise ValueError("expected (..., 65, 65)")
    if a.dtype.kind != "f" or a.dtype.itemsize != 8:
        raise TypeError("expected float64")
    if not np.isfinite(a).all():
        raise ValueError("nonfinite input")
    with np.errstate(over="raise", invalid="raise"):
        out = _axis(_axis(a, -2), -1)
        out *= 0.65/330
    return np.ascontiguousarray(out, dtype="<f8")
