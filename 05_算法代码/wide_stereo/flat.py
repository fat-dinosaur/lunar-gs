"""An estimated, same-texture null experiment for forward splatting."""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import map_coordinates


def shared_texture(images, residual_m, slopes, step_m=2.):
    z = np.asarray(residual_m, dtype=float)
    if slopes.shape != (2, *z.shape, 2) or images.shape != (2, *z.shape) or step_m <= 0:
        raise ValueError("chart")
    s, e = np.indices(z.shape)
    pix = np.where(np.isfinite(z), z, 0.)/step_m
    values = np.stack([map_coordinates(image.astype(float), (s+p[..., 1]*pix, e+p[..., 0]*pix),
                                       order=1, mode="constant", cval=np.nan, prefilter=False)
                       for image, p in zip(images, slopes)])
    both = np.isfinite(values).all(axis=0) & np.isfinite(z)
    if both.sum() < 25:
        return np.full_like(z, np.nan)
    lo, mid, hi = np.quantile(values[:, both], [.1, .5, .9], axis=1)
    if np.any(hi-lo <= 1e-12):
        return np.full_like(z, np.nan)
    norm = (values-mid[:, None, None])/(hi-lo)[:, None, None]
    return np.where(both, .5+.25*np.mean(norm, axis=0), np.nan)


def negative_control(images, residual_init_m, slopes, gs, gs_usable, *, step_m=2., steps=40):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from relief_update import refine
    image = shared_texture(images, residual_init_m, slopes, step_m)
    base = np.where(np.isfinite(image), 0., np.nan)
    if not np.isfinite(base).any():
        use = np.zeros_like(base, bool)
        b = np.zeros_like(base)
    else:
        a = refine(np.stack((image, image)), base, slopes, gsd_m=step_m, steps=steps,
                   device="cpu", max_abs_m=60., max_update_m=2.5,
                   anchor=.00020, curvature=.00065, affine=True, photo=True)
        use = a["usable"] & gs_usable & np.isfinite(a["residual_m"]) & np.isfinite(gs)
        b = np.where(use, a["residual_m"], 0.)
    return dict(artifact=b, corrected=gs-b, reverse=gs+b, control_usable=use)
