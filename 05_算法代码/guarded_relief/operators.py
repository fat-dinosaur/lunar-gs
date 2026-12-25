"""E016 public fixed dictionary and direct checks independent of graph optimization."""
import numpy as np

N = 33
CENTER = 16
RADII = (4, 8, 12)
SIDES = tuple(CENTER + sign * r for r in RADII for sign in (-1, 1))
TICKS = 1 << 40  # exact dyadic action coordinates per metre


def _heights(x, name, *, limit=4):
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
            or x.dtype.kind != "f" or x.dtype.itemsize != 8):
        raise TypeError(f"{name} must be a float64 ndarray")
    if x.shape != (N, N) or not np.isfinite(x).all() or np.any(np.abs(x) > limit):
        raise ValueError(f"{name} must be finite [33,33] within +/-{limit} m")
    return np.array(x, dtype=np.float64, order="C", copy=True)


def _ticks(x, name):
    scaled = _heights(x, name) * TICKS
    if not np.array_equal(scaled, np.rint(scaled)):
        raise ValueError(f"{name} off 2^-40 m grid")
    return scaled.astype(np.int64)


def _profile(x, name):
    a = _ticks(x, name)
    if np.any(np.abs(np.diff(a, axis=1)) > TICKS // 4):
        raise ValueError(f"{name} violates along-row slope bound")
    return a


def contrasts(heights_m):
    """Return metre contrasts [33,3,2] indexed by row, radius (4,8,12), side (-,+)."""
    a = _heights(heights_m, "heights_m", limit=60)
    return (a[:, SIDES] - a[:, [CENTER]]).reshape(N, len(RADII), 2)


def symmetric(heights_m):
    """Return unprotected two-sided mean contrasts [33,3] in metres."""
    return contrasts(heights_m).mean(axis=2)


def _check_range(move, lo, hi, q, kind):
    bad = (move < q * np.minimum(0, hi)) | (move > q * np.maximum(0, lo))
    if bad.any():
        raise ValueError(f"{kind} violation at index {tuple(np.argwhere(bad)[0])}")


def verify_action(x, initial_m, lower, upper, *, q=2):
    """Verify the entire box analytically. Does not validate inputs' physical origin."""
    if type(q) is not int or q not in (1, 2):
        raise ValueError("q must be 1 or 2")
    z = _profile(initial_m, "initial_m")
    v = _profile(x, "estimate") - z
    a, b = _ticks(lower, "lower") - z, _ticks(upper, "upper") - z
    if np.any(a > b):
        raise ValueError("inverted box")
    _check_range(v, a, b, q, "point")
    # Direct substitution of the two opposite corners in each signed difference.
    for xcol in SIDES:
        _check_range(v[:, xcol] - v[:, CENTER], a[:, xcol] - b[:, CENTER],
                     b[:, xcol] - a[:, CENTER], q, f"contrast column {xcol}")
    return True
