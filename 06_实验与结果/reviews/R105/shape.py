"""R105 post-prediction scoring, metres on the full E025 grid. NumPy only."""
import math

import numpy as np

__all__ = ["summarise"]

_N, _K = 65, 5
_ZERO = 32.0 * np.finfo(np.float64).eps


def _axes():
    """Each 1-D sample contributes in total 1 across its overlapping windows."""
    n = _N - _K + 1
    j = np.arange(_K)
    cover = np.convolve(np.ones(n), np.ones(_K))
    share = 1.0 / cover[np.arange(n)[:, None] + j]
    w = share / share.sum(axis=1, keepdims=True)
    axis = j - (w * j).sum(axis=1, keepdims=True)
    axis /= np.sqrt((w * axis**2).sum(axis=1, keepdims=True))
    # Residual coordinates are multiplied by sqrt(share_row*share_col) / N.
    root = np.sqrt(share[:, None, :, None] * share[None, :, None, :]) / _N
    arrays = w, axis, w * axis, root
    for a in arrays:
        a.flags.writeable = False
    return arrays


_W, _AXIS, _SLOPE, _ROOT = _axes()


def _detail(z):
    if np.ma.isMaskedArray(z):
        raise ValueError("masked grid is outside the common support")
    a = np.asarray(z)
    if a.shape != (_N, _N) or a.dtype.kind not in "fiu":
        raise ValueError("expected a real 65 by 65 elevation grid")
    a = np.asarray(a, dtype=np.float64, order="C")
    if not np.isfinite(a).all():
        raise ValueError("all elevations must be finite")

    # Independent scaling avoids squaring very large or very small elevations.
    scale = float(np.max(np.abs(a)))
    if scale == 0.0:
        return None, 0.0, 0.0
    p = np.lib.stride_tricks.sliding_window_view(a / scale, (_K, _K))
    p = p - p[..., 2:3, 2:3]
    # Products of row and column weights make the two centred axes orthogonal.
    mean = np.einsum("ijab,ia,jb->ij", p, _W, _W)
    south = np.einsum("ijab,ia,jb->ij", p, _SLOPE, _W)
    east = np.einsum("ijab,ia,jb->ij", p, _W, _SLOPE)
    p -= mean[:, :, None, None]
    p -= south[:, :, None, None] * _AXIS[:, None, :, None]
    p -= east[:, :, None, None] * _AXIS[None, :, None, :]
    v = (p * _ROOT).ravel()
    power = float(np.sum(v * v))
    if power <= _ZERO**2:
        return None, 0.0, 0.0
    return v, power, scale


def summarise(x, pred) -> dict[str, float]:
    """Compare two complete 65x65 grids after prediction has been frozen.

    Use 5x5 local affine residuals. A is true detail RMS, B the signed
    amplitude of predicted detail along truth, C its orthogonal RMS.
    R² = (B-A)² + C². For affine truth B=0 and C=R. All four are in m.
    Neither the residuals nor these scores may be used to form predictions.
    """
    u, uu, sx = _detail(x)
    v, vv, sy = _detail(pred)
    a = math.sqrt(uu) * sx
    if u is None or v is None:
        b, c = 0.0, math.sqrt(vv) * sy
    else:
        ratio = float(np.sum(u * v)) / uu
        b = ratio * math.sqrt(uu) * sy
        rem = v - ratio * u
        c = math.sqrt(float(np.sum(rem * rem))) * sy
    r = math.hypot(b - a, c)
    if not all(map(math.isfinite, (a, b, c, r))):
        raise ValueError("score exceeds binary64 range")
    return {"truth_detail_rms_m": a, "aligned_detail_m": b,
            "unmatched_rms_m": c, "detail_rmse_m": r}
