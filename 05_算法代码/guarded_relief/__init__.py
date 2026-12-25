"""E016 conditional joint actions. The only predictor inputs are the two arrays and a flag."""
import numpy as np

from .check import verify_optimum
from .operators import CENTER, RADII, SIDES, _profile, contrasts, symmetric, verify_action

OUTPUTS = ("initial", "lower", "upper", "gs", "guard", "boundary",
           "proposed1", "direct1", "projected", "risk", "proposed", "direct")
__all__ = ["predict", "OUTPUTS", "CENTER", "RADII", "SIDES", "contrasts", "symmetric",
           "verify_action", "verify_optimum"]


def predict(codes, initial_m, *, verified_nonempty=False):
    """Return independent float64 [33,33] maps. See plan.md for the contract.

    codes is the E011 int32 [2,33,33] pair. initial_m is float64 [33,33] on the
    2^-40 m grid, within +/-4 m with along-row slope at most 1/4. Pass True
    only for independently established true-world membership in the contract.
    A contradiction yields NaN endpoints. Without authorization or on a
    contradiction every protected output stays at the initial estimate.
    """
    if type(verified_nonempty) is not bool:
        raise TypeError("verified_nonempty must be a Boolean")
    _profile(initial_m, "initial_m")
    z = np.array(initial_m, dtype=np.float64, order="C", copy=True)
    from guarded_gs import predict as baseline
    from .solver import JOINT, _optimize

    old = baseline(codes, z, verified_nonempty=verified_nonempty)
    lo, hi, gs = old["lower"], old["upper"], old["proposal"]
    out = dict(initial=z, lower=lo, upper=hi, gs=gs, guard=old["guard"])
    if verified_nonempty and np.isfinite(lo).all() and np.isfinite(hi).all():
        out["boundary"] = np.clip(z, lo, hi)
        out.update(_optimize(z, lo, hi, gs))
    else:
        out.update({key: z.copy() for key in ("boundary", *JOINT)})
    return {key: out[key] for key in OUTPUTS}
