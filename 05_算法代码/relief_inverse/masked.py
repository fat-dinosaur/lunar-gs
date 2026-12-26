"""Optional mask adapter for missing projection slopes. No estimator changes."""
import numpy as np

from relief_update.relief_update import _array
from .relief_inverse import refine as _inverse


def refine(images, residual_init_m, slopes, gsd_m=2., *, solver=_inverse, **options):
    """Drop cells with unknown geometry from both views, then restore their input.

    solver may also be relief_update.refine for a matched forward control.
    Finite slopes are passed through unchanged. This adapter is separate from
    the frozen synthetic study, in which all projection slopes are known.
    """
    field = _array(slopes, "slopes")
    if not np.isnan(field).any():
        return solver(images, residual_init_m, slopes, gsd_m, **options)
    init = _array(residual_init_m, "residual_init_m")
    if init.ndim != 2 or field.shape not in ((2, 2), (2, *init.shape, 2)):
        raise ValueError("expected [N,N] heights and [2,2] or [2,N,N,2] slopes")
    if np.any(np.abs(init) > options.get("max_abs_m", 60.)):
        raise ValueError("initial height out of bounds")
    missing = np.broadcast_to(np.isnan(field).any(axis=(0, -1)), init.shape)
    clean = np.where(missing, np.nan, init)
    if field.ndim == 2:
        safe = np.zeros_like(field)
    else:
        safe = np.where(missing[None, :, :, None], 0., field)
    result = solver(images, clean, safe, gsd_m, **options)
    for name in ("init_m", "residual_m"):
        result[name][missing] = init[missing]
    result["delta_m"][missing] = np.where(np.isnan(init[missing]), np.nan, 0.)
    if "warped" in result:
        result["warped"][:, missing] = np.nan
        result["inverse_weight"][:, missing] = 0.
    return result
