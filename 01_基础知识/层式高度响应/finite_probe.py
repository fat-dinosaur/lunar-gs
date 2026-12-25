"""Post hoc non-linear reflection checks. All input arrays are created here."""
import math

import numpy as np
import torch

from channel_probe import rms
from source_check import BASE, extract, model_suite, source


def runners():
    code = source(BASE)
    original = "depth = -.5*z.flatten() + .5"
    if code.count(original) != 1:
        raise ValueError("unrecognized depth")
    flip = code.replace(original, "depth = .5*z.flatten() + .5")
    rev = extract(flip, BASE, ["_stencil", "_Splat"], torch=torch)._Splat
    variants = {name: model for name, _, model in model_suite() if name != "1.5"}
    variants["reversed"] = rev
    functions = ["_solve_axis", "_bend", "_sample", "_exposure", "_fit"]
    return {name: extract(code, BASE, functions, _Splat=model, np=np,
                          math=math, torch=torch, F=torch.nn.functional)._fit
            for name, model in variants.items()}


def run():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    fits = runners()
    n = 30
    y, x = np.indices((n, n))
    bright = (y % 3 == 0)
    angle = math.tan(math.radians(20.))
    slopes = np.array([[angle, 0.], [-angle, 0.]])
    init = np.zeros((n, n))
    mask = None
    exposure_error = {"max_gain_error": 0., "max_bias_error": 0.}
    gauges = {}

    def evaluate(M, s, method, step, bias):
        nonlocal mask
        images = np.stack([M+s/128, M-s/128])
        out = fits[method](images, init, slopes, 1.5, step, .00020, .00065,
                           False, True, 60., 2.5, .60)
        for key, expected in (("gain", 1.), ("bias", bias)):
            a = out[key].astype(float)
            field = f"max_{key}_error"
            exposure_error[field] = max(exposure_error[field], float(max(abs(a-expected))))
            np.testing.assert_allclose(a, expected, rtol=0, atol=1.e-6)
        if bias:
            gauges[str(s)] = [float(out["gain"][0]), float(out["bias"][0])]
        if mask is None:
            mask = out["valid"].copy()
            if not mask.any():
                raise ArithmeticError("no common support")
        np.testing.assert_array_equal(mask, out["valid"])
        return out["delta_m"][mask]

    result = {}
    for k in (1, 40):
        null = {m: evaluate(.5+.25*bright, 0, m, k, 0.) for m in fits}
        M = .5+(13*bright+(x % 5)-2)/64
        mixed = {m: np.stack([evaluate(M, s, m, k, -1/64) for s in (-1, 0, 1)])
                 for m in ("normalized", "0.5", "reversed")}
        controls = dict(null_normalized_max_m=float(np.max(abs(null["normalized"]))),
                        null_reflection_max_m=float(np.max(abs(null["0.5"]+null["reversed"]))),
                        normalized_oddness_max_m=float(np.max(abs(mixed["normalized"]+
                                                                    mixed["normalized"][::-1]))),
                        reflection_max_m=float(np.max(abs(mixed["0.5"]+mixed["reversed"][::-1]))))

        def stats(a):
            minus, zero, plus = a
            return dict(rms_Z_m=rms(zero), rms_O_m=rms((plus-minus)/2),
                        rms_even_minus_Z_m=rms(.5*(plus+minus)-zero))
        result[str(k)] = dict(controls=controls, valid_count=int(mask.sum()),
                              exposure_error=dict(exposure_error), mixed_gauges=dict(gauges),
                              null_rms_m={m: rms(z) for m, z in null.items()},
                              mixed={m: stats(z) for m, z in mixed.items()})
    if len({tuple(x) for x in gauges.values()}) != 1:
        raise ArithmeticError("exposure changed across signs")
    return result


def check(result):
    for item in result.values():
        if max(item["controls"].values()) >= .0001 or item["null_rms_m"]["0.5"] <= .0001:
            raise ArithmeticError(f"reflection / null prediction failed: {item}")
