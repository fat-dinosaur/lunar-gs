"""Predeclared common-domain image diagnostics and paired geometric checks."""
import hashlib

import numpy as np
from scipy.ndimage import map_coordinates

from .solver import methods_for, require, solve

INIT_MODES = ("zero", "plus", "minus")
BASELINES = ("keep_init", "always_zero")


def rms(x):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, float)))))


def array_digest(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(f"{a.dtype.str}/{a.shape}/".encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def axes(n, spacing_m):
    axis = (np.arange(n)-n//2)*spacing_m
    return np.meshgrid(axis, axis)


def initial(n, spacing_m, init_mode):
    require(init_mode in INIT_MODES and spacing_m > 0., "unregistered initial condition")
    if init_mode == "zero":
        return np.zeros((n, n))
    x, y = axes(n, spacing_m)
    q = .24*np.cos(.37*x-.23*y+.4)+.16*np.sin(.21*x+.5*y)
    q -= q.mean()
    return q*((.25 if init_mode == "plus" else -.25)/rms(q))


class Region:
    def __init__(self, n, pitch):
        self.mid = n//2
        x, y = axes(n, pitch)
        r = np.hypot(x, y)
        self.center = r <= 12.
        self.core = r <= 3.
        self.rim = (r >= 15.) & (r <= 21.)
        self.inside = np.zeros_like(self.center)
        self.inside[4:-4, 4:-4] = True
        require(self.rim.any() and self.core.any(), "insufficient radial extent")

    def depth(self, z):
        return float(z[self.rim].mean()-z[self.core].mean())


def image_error(images, z, slopes, pitch, domain):
    """Common raw-intensity two-view discrepancy after independent cubic B-spline pull."""
    row, col = np.where(domain)
    warped = []
    for im, (east, south) in zip(images, slopes, strict=True):
        coords = np.stack([row+south*z[domain]/pitch, col+east*z[domain]/pitch])
        require(coords.min() >= 0 and coords.max() <= len(z)-1, "projection left support")
        warped.append(map_coordinates(im, coords, order=3, mode="mirror", prefilter=True))
    return rms((warped[0]-warped[1])/2.)


def evaluate(scene, z, init, region, fit=None):
    a = scene["image"]
    t = scene["height_m"]
    use, inside = region.center, region.inside
    err = z-t
    fitted = seconds = eligible = None
    if fit is not None:
        require(fit["valid"][inside | region.rim].all(), "fixed comparison domain unavailable")
        require(np.isfinite(fit["fitted"][:, use]).all(), "nonfinite fitted image")
        eligible = int(fit["valid"].sum())
        fitted = rms(fit["fitted"][:, use]-a[:, use])
        seconds = fit["seconds"]
    return dict(n=int(use.sum()), n_inner=int(inside.sum()), n_valid=eligible,
                center_m=float(z[region.mid, region.mid]), true_center_m=float(t[region.mid, region.mid]),
                depth_m=region.depth(z), true_depth_m=region.depth(t),
                rms_m=rms(z[use]), centered_rms_m=rms(z[use]-z[use].mean()),
                mae_m=float(abs(err[use]).mean()), rmse_m=rms(err[use]),
                inner_mae_m=float(abs(err[inside]).mean()), update_rms_m=rms((z-init)[use]),
                image_pair_rms=image_error(a, z, scene["slope"], scene["spacing_m"], use),
                fitted_rms=fitted, seconds=seconds, prediction_sha256=array_digest(z))


def compare(true_diff, pred_diff, left, right, region):
    use = region.center
    d = true_diff[use]
    p = pred_diff[use]
    require(np.sum(d*d) > 0, "identical reference heights")
    return dict(mean_mae_m=.5*(left["mae_m"]+right["mae_m"]),
                worst_mae_m=max(left["mae_m"], right["mae_m"]),
                mean_rmse_m=.5*(left["rmse_m"]+right["rmse_m"]),
                diff_center_m=float(pred_diff[region.mid, region.mid]),
                diff_depth_m=region.depth(pred_diff), true_diff_depth_m=region.depth(true_diff),
                diff_rms_m=rms(p), true_diff_rms_m=rms(d), diff_mae_m=float(np.mean(abs(p-d))),
                response=float((p@d)/(d@d)))


def measure_pair(plane_scene, pit_scene, *, init_mode="zero", steps=40):
    """Run all methods independently on each side before evaluating either reference."""
    a, b = plane_scene, pit_scene
    for field in ("slope", "spacing_m", "offset_px"):
        require(np.array_equal(a[field], b[field]), "pair geometry changed")
    views = (a["image"], b["image"])
    require(views[0].shape == views[1].shape, "pair dimensions changed")
    pitch = a["spacing_m"]
    n = views[0].shape[-1]
    region = Region(n, pitch)
    init = initial(n, pitch, init_mode)
    init_id = array_digest(init)
    image_ids = tuple(map(array_digest, views))
    identical = image_ids[0] == image_ids[1]
    methods = methods_for(a["slope"])
    fitted = {}
    for k in methods:
        sides = []
        for image in views:
            result = solve(image, init, a["slope"], pitch, method=k,
                           offset_px=a["offset_px"], steps=steps)
            if k != "gs":
                ref = fitted["gs"][len(sides)]
                for field in ("valid", "gain", "bias"):
                    require(np.array_equal(result[field], ref[field]), "method mismatch "+field)
            sides.append(result)
        fitted[k] = sides
    require(init_id == array_digest(init) and image_ids == tuple(map(array_digest, views)),
            "solver modified inputs")
    predictions = {k: tuple(v["height_m"] for v in sides) for k, sides in fitted.items()}
    predictions.update(keep_init=(init, init), always_zero=(np.zeros_like(init),)*2)
    # The first accesses to the references are after all image-only solves.
    d = b["height_m"]-a["height_m"]
    lb_mae = float(.5*abs(d[region.center]).mean()) if identical else None
    lb_rms = .5*rms(d[region.center]) if identical else None
    rows, paired = [], []
    for k, z in predictions.items():
        tag = dict(method=k, init=init_mode, init_sha256=init_id, equal_images=identical)
        sides = []
        for j, scene in enumerate((a, b)):
            fit = fitted[k][j] if k in fitted else None
            metrics = evaluate(scene, z[j], init, region, fit)
            sides.append(metrics)
            rows.append(dict(**tag, side=("plane", "pit")[j], image_sha256=image_ids[j], **metrics))
        pair = compare(d, z[1]-z[0], *sides, region)
        if identical:
            require(sides[0]["prediction_sha256"] == sides[1]["prediction_sha256"] and
                    pair["mean_mae_m"] >= lb_mae-1.e-12 and
                    pair["mean_rmse_m"] >= lb_rms-1.e-12, "identical-image lower bound")
        paired.append(dict(**tag, lower_mae_m=lb_mae, lower_rmse_m=lb_rms, **pair))
    return rows, paired, predictions


def run_pair(plane_scene, pit_scene, *, init_mode="zero", steps=40):
    return measure_pair(plane_scene, pit_scene, init_mode=init_mode, steps=steps)[:2]
