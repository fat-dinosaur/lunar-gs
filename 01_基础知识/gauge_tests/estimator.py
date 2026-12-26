"""Array-only reporting API. No files, matching, terrain lookup or autocalibration."""
import numpy as np
from numpy.linalg import norm
from envelope import bound
from sensor import intersect, measures


def estimate(ref, sec, valid, cap_rad, *, horizontal_m=None, guard_m=None, tolerance_m=None):
    """Two sets of 51 Rays, fixed materials, in centre / lower / higher sample order.

    cap_rad bounds secondary attitude at the recorded rows. Optional horizontal_m is
    an externally justified uniform closure tube at the true height. guard_m is
    (known flank mean contrast, absolute error). Missing controls return no D interval.
    """
    valid = np.asarray(valid)
    if valid.shape != (51,) or valid.dtype != np.bool_ or not valid.all():
        raise ValueError("not all 51 correspondences are valid")
    for bundle in (ref, sec):
        if bundle.uv.shape != (51, 2) or not np.isfinite(bundle.uv).all():
            raise ValueError("expected finite sample/line pairs")
    if not (np.array_equal(ref.sensor.centre, sec.sensor.centre)
            and np.array_equal(ref.sensor.axes, sec.sensor.axes)):
        raise ValueError("inconsistent local coordinate frames")
    main, left, right = sec.uv.reshape(3, 17, 2)
    if not (np.array_equal(main[:, 1], left[:, 1]) and np.array_equal(main[:, 1], right[:, 1])):
        raise ValueError("different native secondary lines")
    if np.any(left[:, 0] >= main[:, 0]) or np.max(abs(left+right-2*main)) > 1e-9:
        raise ValueError("need bracketing, equidistant samples")
    for val in (cap_rad, horizontal_m, tolerance_m):
        if val is not None and (not np.isfinite(val) or val < 0):
            raise ValueError("limits must be finite and nonnegative")
    if cap_rad is None or cap_rad >= np.pi/2:
        raise ValueError("need a small-angle budget")
    step = np.tan(cap_rad/2)
    if min(abs(sec.dir[:, 2])) <= 2*step+step**2:
        raise ValueError("ray near horizon")
    base, gap, d = intersect(ref, sec)
    M = np.sqrt(1+norm(sec.v, axis=1)**2)
    if np.any(norm(d, axis=1)*abs(sec.dir[:, 2]) <=
              (2*step+step**2)*(norm(d, axis=1)+M)):
        raise ValueError("insufficient angular separation")
    b = bound(ref, sec, cap=cap_rad, verify=False)
    val = measures(base)
    ans = dict(relative_m=val[-1], ring_raw_m=val[0], peak_nominal_gap_m=max(norm(gap, axis=1)),
               attitude_only_m=b["relative_bound_mm"]*.001, relative_interval_m=None,
               ring_interval_m=None, meets_tolerance=None)
    if horizontal_m is None:
        return ans
    half = ans["attitude_only_m"] + b["horizontal_cost"]*horizontal_m
    ans["relative_interval_m"] = [val[-1]-half, val[-1]+half]
    if guard_m is None:
        return ans
    mean, budget = guard_m
    if not np.isfinite([mean, budget]).all() or budget < 0:
        raise ValueError("invalid flank constraint")
    mid, radius = val[-1]+mean, half+budget
    ans["ring_interval_m"] = [mid-radius, mid+radius]
    if tolerance_m is not None:
        ans["meets_tolerance"] = bool(radius <= tolerance_m)
    return ans


def self_test(ref, sec):
    mask = np.ones(51, dtype=bool)
    attempt = estimate(ref, sec, mask, .000020)
    assert attempt["ring_interval_m"] is None and attempt["relative_interval_m"] is None
    partial = estimate(ref, sec, mask, .000020, horizontal_m=.002)
    assert partial["ring_interval_m"] is None
    full = estimate(ref, sec, mask, .000020, horizontal_m=.002, guard_m=(0., .002),
                    tolerance_m=.020)
    assert full["ring_interval_m"][0] <= 2. <= full["ring_interval_m"][1]
    mask[18] = False
    try:
        estimate(ref, sec, mask, .000020)
    except ValueError:
        return full
    raise AssertionError("missing control accepted")
