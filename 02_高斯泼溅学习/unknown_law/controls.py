"""Predeclared controls evaluated for every image, no label-based branching."""
import numpy as np
from . import ratios, solve, profile, finish


def suite(images, geometry):
    y = ratios(images, geometry)
    estimates = {}
    losses = {}
    estimates["profile"], losses["profile"] = solve(y, geometry)
    r, t = profile(y, geometry, intercept=False)
    estimates["profile_unit"], losses["profile_unit"] = finish(
        r, geometry, intercept=False, exponent=t, profiled=True)
    estimates["geom"], losses["geom"] = finish(y, geometry)
    q = geometry.sums
    # log arithmetic mean of the two responses at each point, not mean log.
    mixed = geometry.lambert+np.log1p(1./q[1])-np.log1p(1./q[0])
    for method, signal in (("lambert", geometry.lambert),
                           ("ls", geometry.lambert+geometry.law_axis), ("mix", mixed)):
        for intercept in (False, True):
            key = method if intercept else method+"_unit"
            estimates[key], losses[key] = finish(y-signal, geometry, intercept=intercept)
        assert (losses[method] <= losses[method+"_unit"]+1.e-14).all()
    for k in ("lambert", "ls", "profile_unit"):
        assert (losses["profile"] <= losses[k]+1.e-14).all()
    # First select the best (endpoint, discrete depth); refine within that endpoint only.
    key = min(("lambert", "ls"), key=lambda k: estimates[k].mse)
    estimates["endpoint"], losses["endpoint"] = estimates[key], losses[key]
    return estimates, losses, key
