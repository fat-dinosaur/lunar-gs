"""Counterfactual repeated camera only. Not applicable to a pair of distinct tracks."""
import numpy as np


def repeat_floor(values, suns, width_m, *, abs_error=0.):
    """Lower bound on |d| (m), under the common-ray assumptions in REPEAT.md.

    The two images have arbitrary positive gain. abs_error must be a simultaneous
    hard bound on all intensity errors, not an estimated standard deviation.
    """
    y, s = np.asarray(values, float), np.asarray(suns, float)
    err = np.broadcast_to(np.asarray(abs_error, float), y.shape)
    if (s.shape != (2, 3) or not np.isfinite(s).all() or s[0, 2] != s[1, 2]
            or s[0, 2] <= 0 or np.max(abs(np.linalg.norm(s, axis=1)-1.)) > 1.e-12
            or not np.isfinite(width_m) or width_m <= 0.
            or y.ndim < 2 or y.shape[0] != 2 or not y.size
            or not np.isfinite(y).all() or not np.isfinite(err).all()
            or np.min(err) < 0. or np.min(y-err) <= 0. or not np.isfinite(y+err).all()):
        raise ValueError("need positive intensity intervals, width and common solar elevation")
    lo, hi = np.log(y-err), np.log(y+err)
    length = max(0., np.max(lo[1]-hi[0])-np.min(hi[1]-lo[0]))
    delta = np.linalg.norm(s[0, :2]-s[1, :2])
    if length == 0. or delta == 0.:
        return 0.
    a = -np.expm1(-length/2.)
    denom = np.hypot(np.linalg.norm(s[0, :2])*a, delta*np.exp(-length/4.))
    return float(width_m*np.sqrt(np.e)*s[0, 2]*a/denom)
