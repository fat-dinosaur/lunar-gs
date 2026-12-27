"""Tangent-only photometry on a registered E029 design. No label or inverse change."""
import numpy as np
from pit_forward import profile, reflectance
from pit_inverse.optics import check


def tangent(op, view, depth, shape, law):
    """op must have been built with this depth and shape, in the same camera."""
    check(not op.ray_only and not op.frame.holdout, "A Gaussian design required")
    check((view.pid, view.sample0, view.line0, view.rotation_deg) == op.frame.key,
          "stale camera")
    _, p, q = profile(op.gx, op.gy, depth, shape)
    light = reflectance(p, q, view.sun, view.view, law)
    check(np.min(light) > .02 and np.isfinite(light).all(), "unlit tangent element")
    return op.gauss.apply(light)
