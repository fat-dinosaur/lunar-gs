"""Conditional E011 predictor. See protocol.md before authorizing an update."""
from time import perf_counter

import numpy as np

from certified_patch import scan, shorten
from relief_update import refine
from .inverse import Inconsistent, N, Q, box_bounds, _check

__all__ = ["predict"]
_CAMERA = dict(gsd_m=1, slopes=("-1/2", "1/2"), shift_m=("1/16", "1/16"),
               cap_m=4, slope="1/4", linked=True)


def _compute(codes, initial_m, verified_nonempty, trace=None):
    _check(codes)
    if (not isinstance(initial_m, np.ndarray) or np.ma.isMaskedArray(initial_m)
            or initial_m.dtype.kind != "f" or initial_m.dtype.itemsize != 8):
        raise TypeError("initial_m must be a float64 ndarray")
    if (initial_m.shape != (N, N) or not np.isfinite(initial_m).all()
            or np.max(np.abs(initial_m)) > 60):
        raise ValueError("finite [33,33] heights within frozen GS capacity required")
    if not isinstance(verified_nonempty, bool):
        raise TypeError("verified_nonempty must be a Boolean")
    z = np.array(initial_m, dtype=np.float64, copy=True, order="C")
    start = perf_counter()
    images = codes.astype(np.float32)/np.float32(Q)
    camera = np.array([[-.5, 0.], [.5, 0.]])
    gs = refine(images, z, camera, gsd_m=1., steps=40, device="cpu")
    c = np.array(gs["residual_m"], dtype=np.float64, copy=True)
    if not np.isfinite(c).all():
        raise ArithmeticError("nonfinite frozen proposal")
    out = dict(proposal=c, half=(z+c)*.5)
    after_gs = perf_counter()
    try:
        coarse, tight = box_bounds(codes)
        after_inverse = perf_counter()
        loose = scan(*coarse, **_CAMERA)
        after_loose = perf_counter()
        single = scan(*tight, scales=(1,), **_CAMERA)
        after_single = perf_counter()
        guard = scan(*tight, **_CAMERA)
        sets = dict(loose=loose, single=single, guard=guard)
        if any(s.empty for s in sets.values()):
            raise Inconsistent("empty height outer set")
        for name, outer in sets.items():
            out[name] = shorten(outer, z, c, verified_nonempty=verified_nonempty)
        out["lower"], out["upper"] = guard.envelope_m()
        if trace is not None:
            end = perf_counter()
            trace.update(coarse=coarse, tight=tight, sets=sets, gs_ms=1000*(after_gs-start),
                         inverse_ms=1000*(after_inverse-after_gs),
                         loose_ms=1000*(after_loose-after_inverse),
                         single_ms=1000*(after_single-after_loose),
                         guard_and_outputs_ms=1000*(end-after_single),
                         total_ms=1000*(end-start))
    except Inconsistent:
        out.update(loose=z.copy(), single=z.copy(), guard=z.copy(),
                   lower=np.full_like(z, np.nan), upper=np.full_like(z, np.nan))
    return out


def predict(codes, initial_m, *, verified_nonempty=False):
    """Return absolute proposal, half, loose, single, guard, lower and upper.

    Inputs are int32 [2,33,33] and float64 [33,33]. Only pass True for an
    independently verified nonempty model satisfying the entire contract.
    Otherwise protected estimates stay at initial_m. A detected contradiction
    disables all protected updates and marks both envelopes NaN.
    """
    return _compute(codes, initial_m, verified_nonempty)
