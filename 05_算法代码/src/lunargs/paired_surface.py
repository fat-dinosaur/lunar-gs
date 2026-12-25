"""Two-view height refinement with fixed camera support and matched starting states.

The geometry solver uses only observation-to-observation warps. The Gaussian
solver fits one shared radiance grid. Their convex combination has the same
height prior. Coordinates inside the optimizer are in grid pitches, z up.
"""
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np
import torch

from . import pyramid


MODES = ("geometry", "gaussian", "joint")


@dataclass(frozen=True)
class _Start:
    images: torch.Tensor
    angles: tuple
    sigma: torch.Tensor
    maximum: float
    initial: torch.Tensor
    gray: torch.Tensor
    weights: torch.Tensor
    sensor: torch.Tensor
    ground: torch.Tensor
    opt: pyramid._Options


def _support(h, w, angles, maximum, sigma):
    """Height-independent intersections over both views and the full z interval."""
    cx = (w - 1) / 2
    x = torch.arange(w, dtype=torch.float64) - cx
    a = torch.deg2rad(torch.tensor(angles, dtype=x.dtype))[:, None]
    c, shift = a.cos(), maximum * a.sin().abs()
    halo = 2 + math.ceil(3 * sigma)
    # Safe detector rays after reserving the splat and detector stencil.
    sensor = (x.abs() <= cx * c - shift - halo).all(0)
    rows = torch.arange(h)
    sensor = sensor[None, :] & ((rows >= halo) & (rows < h-halo))[:, None]
    # A separate world-grid mask keeps all four interpolant taps on chip.
    ground = (x.abs() * c + shift <= cx - 2).all(0)
    if not sensor.any() or not ground.any():
        raise ValueError("empty common field of view")
    return sensor, ground


def _validate(images, angles_deg, gsd_m, steps, seed, device):
    if torch.device(device).type != "cpu":
        raise ValueError("CPU only")
    if isinstance(images, torch.Tensor):
        if images.device.type != "cpu":
            raise ValueError("expected CPU images")
        images = images.detach().numpy()
    if np.ma.isMaskedArray(images) or np.ma.isMaskedArray(angles_deg):
        raise ValueError("masked inputs unsupported")
    data, angles = np.asarray(images), np.asarray(angles_deg)
    if (data.ndim != 3 or data.shape[0] != 2 or min(data.shape[1:]) < 4
            or data.dtype.kind != "f" or not np.isfinite(data).all()
            or data.min() < 0 or data.max() > 1):
        raise ValueError("expected two finite [0,1] floating images of shape [2,H,W]")
    if (angles.shape != (2,) or angles.dtype.kind not in "iuf" or not np.isfinite(angles).all()
            or np.max(np.abs(angles.astype(float))) >= 90 or angles[0] == angles[1]):
        raise ValueError("require two distinct angles in (-90,90)")
    if (isinstance(gsd_m, bool) or not isinstance(gsd_m, Real)
            or not math.isfinite(gsd_m) or gsd_m <= 0):
        raise ValueError("positive finite gsd_m required")
    if (isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0
            or isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**63):
        raise ValueError("invalid steps or seed")
    return data.astype(np.float64), tuple(angles.astype(float))


def _initialize(images, angles, gsd, seed, opt):
    h, w = images.shape[1:]
    maximum = opt.max_abs_m / gsd
    sensor, ground = _support(h, w, angles, maximum, opt.detector_sigma_px)
    med = np.median(images[:, sensor.numpy()], axis=1)
    gain = float(np.clip(med[0] / med[1], .5, 2.)) if med.min() > 1.e-6 else 1.
    data = images.copy()
    data[1] = np.clip(data[1] * gain, 0., 1.)
    sigma = torch.tensor([opt.noise_sd, opt.noise_sd * gain], dtype=torch.float32)
    # The frozen initializer uses one nominal noise level for both cameras.
    sweep, gap = pyramid._sweep(data, angles, gsd, opt)
    gray = torch.tensor(pyramid._sample(data, angles, sweep).mean(0), dtype=torch.float32)
    weights = pyramid._structure(gray, gap, opt)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    gray = (gray + 1.e-4 * torch.randn(gray.shape, generator=gen, dtype=gray.dtype)).clamp(0, 1)
    return _Start(torch.tensor(data, dtype=torch.float32), angles, sigma, maximum,
                  torch.tensor(sweep, dtype=torch.float32).clamp(-maximum, maximum),
                  gray, weights, sensor, ground, opt)


def _cubic(image, u):
    """Catmull-Rom interpolation in each row and variance gain for white noise."""
    left = u.floor().long()
    t = u - left
    taps = (-.5*t*(1-t).square(), 1 + t.square()*(1.5*t - 2.5),
            .5*t*(1 + t*(4 - 3*t)), -.5*t.square()*(1-t))
    value = sum(image.gather(1, left + i) * w for i, w in enumerate(taps, -1))
    return value, sum(w.square() for w in taps)


def _pair(z, state):
    cx = (z.shape[1]-1)/2
    x = torch.arange(z.shape[1], dtype=z.dtype)[state.ground] - cx
    values, variance = [], 0.
    for image, angle, noise in zip(state.images, state.angles, state.sigma, strict=True):
        a = math.radians(angle)
        u = cx + x * math.cos(a) - z[:, state.ground] * math.sin(a)
        value, gain = _cubic(image, u)
        values.append(value)
        variance = variance + noise.square() * gain
    # This debiased score can be negative. Clipping it would alter its derivative.
    return ((values[0] - values[1]).square() - variance).mean() / 4


def _appearance(z, gray, state, render):
    mse = 0.
    for out, source, crop in render.strips():
        image, _ = render(z[source], gray[source])
        diff = image[:, crop] - state.images[:, out]
        mse = mse + (diff.square() * state.sensor[out]).sum()
    roughness = sum(gray.diff(dim=i).square().mean() for i in (0, 1))
    return mse / (2 * state.sensor.sum()) + state.opt.radiance_weight * roughness


def _objective(z, gray, state, mode, render):
    prior = state.opt.smooth_weight * pyramid._regularizer(z, state.weights)
    if mode == "geometry":
        return prior + _pair(z, state)
    if mode == "gaussian":
        return prior + _appearance(z, gray, state, render)
    if mode == "joint":
        return prior + .5 * (_pair(z, state) + _appearance(z, gray, state, render))
    raise ValueError("unrecognized mode")


def _optimize(state, mode, steps):
    opt = state.opt
    height = state.initial.clone()
    h, w = height.shape
    # No Gaussian operations or radiance updates in geometry optimization.
    render = None if mode == "geometry" else pyramid._Splat(h, w, state.angles, opt)
    gray = torch.nn.Parameter(state.gray.clone(), requires_grad=render is not None)
    levels = opt.levels
    for i, scale in enumerate(levels):
        length = steps * (i+1) // len(levels) - steps * i // len(levels)
        if not length:
            continue
        delta = torch.nn.Parameter(height.new_zeros(math.ceil(h/scale), math.ceil(w/scale)))
        groups = [{"params": [delta], "lr": opt.lr_z}]
        if render is not None:
            groups.append({"params": [gray], "lr": opt.lr_gray})
        adam = torch.optim.Adam(groups)
        for k in range(length):
            decay = .55 + .45 * math.cos(math.pi*k/length)
            adam.param_groups[0]["lr"] = opt.lr_z * decay
            if render is not None:
                adam.param_groups[1]["lr"] = opt.lr_gray * decay
            adam.zero_grad(set_to_none=True)
            z = (height + pyramid._resize(delta, h, w)).clamp(-state.maximum, state.maximum)
            loss = _objective(z, gray, state, mode, render)
            if not torch.isfinite(loss):
                raise ArithmeticError("nonfinite objective")
            loss.backward()
            adam.step()
            with torch.no_grad():
                gray.clamp_(0, 1)
        height = (height + pyramid._resize(delta.detach(), h, w)).clamp(-state.maximum, state.maximum)
    return height, gray.detach()


@torch.no_grad()
def _readout(z, gray, state, gsd):
    # Diagnostic renderings only. All three arms are evaluated at centers_m.
    h, w = z.shape
    render = pyramid._Splat(h, w, state.angles, state.opt)
    nadir = pyramid._Splat(h, w, [0.], state.opt)
    mean, opacity = nadir(z, z, camera=False)
    initial, _ = nadir(state.initial, state.initial, camera=False)
    fitted = torch.empty_like(state.images)
    for out, source, crop in render.strips():
        fitted[:, out] = render(z[source], gray[source])[0][:, crop]
    fields = dict(centers_m=z * gsd, mean_m=mean[0] * gsd, opacity=opacity[0], fitted=fitted,
                  init_m=state.initial * gsd, init_mean_m=initial[0] * gsd, init_gray=state.gray,
                  init_weights=state.weights, gray=gray, sensor_mask=state.sensor,
                  pair_mask=state.ground.expand(h, -1))
    if not all(torch.isfinite(v).all() for v in fields.values()):
        raise ArithmeticError("nonfinite reconstruction")
    return {k: v.numpy().copy() for k, v in fields.items()}


def fit_scene(images, angles_deg, gsd_m, *, mode="joint", steps=60, seed=11, device="cpu",
              noise_sd=.015, detector_sigma_px=.65, chunk_rows=32):
    """Refine one grayscale pair [2,H,W] with known local orthographic cameras.

    x right, y down, z up. Pixel u=(x*cos(a)-z*sin(a))/gsd_m+(W-1)/2,
    a signed in degrees. No scene labels or reference data are accepted.
    mode is geometry, gaussian or joint. All modes initialize independently
    and identically given the same inputs. Return centers_m as the primary
    surface. The mean_m and fitted arrays are diagnostic Gaussian readouts
    (geometry keeps the initial gray). Fitted images use the normalized
    photometric scale. sensor_mask and pair_mask are fixed data supports,
    not validity estimates. Run with one CPU thread.
    """
    if mode not in MODES:
        raise ValueError("mode must be geometry, gaussian or joint")
    data, angles = _validate(images, angles_deg, gsd_m, steps, seed, device)
    opt = pyramid._Options(noise_sd=noise_sd, detector_sigma_px=detector_sigma_px,
                           chunk_rows=chunk_rows)
    prior_threads = torch.get_num_threads()
    try:
        if prior_threads != 1:
            torch.set_num_threads(1)
        state = _initialize(data, angles, float(gsd_m), seed, opt)
        with torch.enable_grad():
            z, gray = _optimize(state, mode, int(steps))
        return _readout(z, gray, state, float(gsd_m))
    finally:
        if prior_threads != 1:
            torch.set_num_threads(prior_threads)
