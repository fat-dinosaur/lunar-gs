"""Test the discrete height-layer origin while preserving geometry, data and initialization."""
import math

import numpy as np
import torch

from .solver import phase_model, require, solve
from .metrics import Region, evaluate, rms

PHASES = (.125, .5, .875, 1.5)


def probe():
    """Analytic derivative from adjacent-row contrast, in physical height units."""
    n, g = 17, 1.5
    center = n//2
    slopes = torch.tensor([[math.tan(math.radians(20)), 0.],
                           [-math.tan(math.radians(20)), 0.]], dtype=torch.float64)
    gray = torch.full((n, n), .2, dtype=torch.float64)
    gray[center-1, :] = .3
    side = math.exp(-.5/.6**2)
    tap = side/(1.+2.*side)**2
    mean = .2+.1*side/(1.+2.*side)
    rows = []
    for phase in PHASES:
        renderer = phase_model(phase)(slopes, torch.ones_like(gray, dtype=torch.bool), .60)
        def signal(z):
            return renderer.render(z/g, gray)[0][:, center, center].mean()
        height = torch.zeros_like(gray, requires_grad=True)
        loss = signal(height)
        loss.backward()
        ad = float(height.grad[center-1, center])
        step = torch.zeros_like(gray)
        step[center-1, center] = 1.e-5
        fd = float((signal(step)-signal(-step))/2.e-5)
        p = phase % 1.
        q = 1.-p
        factor = ((1.-math.exp(-q))/q-math.exp(-q)*(1.-math.exp(-p))/p)/(1.-math.exp(-1.))
        exact = .5*tap*(.3-mean)*factor/g
        require(abs(ad-exact) <= 1.e-11 and abs(fd-ad) <= 1.e-9, "layer-phase derivative")
        rows.append(dict(phase=phase, signal=float(loss.detach()), derivative_per_m=ad,
                         analytic_per_m=exact, finite_difference_per_m=fd))
    return rows


def contrast(plane, original):
    """Only the material-constant-in-x, horizontal plane and its own re-rendered image."""
    pitch = plane["spacing_m"]
    region = Region(len(original), pitch)
    init = np.zeros_like(original)
    results, estimates = [], {}
    for p in PHASES:
        if p == .5:
            z, fit = original, None
        else:
            fit = solve(plane["image"], init, plane["slope"], pitch, method="gs",
                        offset_px=plane["offset_px"], layer_intercept=p)
            z = fit["height_m"]
        estimates[p] = z
        metrics = evaluate(plane, z, init, region, fit)
        results.append(dict(phase=p, rms_m=metrics["rms_m"], mae_m=metrics["mae_m"],
                            image_pair_rms=metrics["image_pair_rms"],
                            prediction_sha256=metrics["prediction_sha256"]))
    def dist(a, b):
        return rms((estimates[a]-estimates[b])[region.center])
    integer = dist(.5, 1.5)
    differences = [dict(phase_a=a, phase_b=b, diff_rms_m=dist(a, b))
                   for a, b in ((.125, .5), (.5, .875), (.125, .875))]
    largest = max(x["diff_rms_m"] for x in differences)
    return dict(integer_shift_rms_m=integer, noninteger=differences, results=results,
                distinguishable=largest > max(1.e-5, 10.*integer))
