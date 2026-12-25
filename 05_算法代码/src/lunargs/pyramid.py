"""Plane-sweep initialization and multiscale differentiable surface splats.

Only normalized grayscale images and the signed orthographic cameras enter
the solver. Internally lengths are in grid pitches, including height.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class _Options:
    max_abs_m: float = 3.0
    increment_m: float = 0.1
    window: int = 5
    noise_sd: float = 0.015
    detector_sigma_px: float = 0.65
    sigma_xy_px: float = 0.5
    layer_px: float = 1.0
    optical_thickness: float = 1.0
    smooth_weight: float = 0.00040
    radiance_weight: float = 0.005
    adaptive: bool = True
    lr_z: float = 0.10
    lr_gray: float = 0.012
    levels: tuple = (4, 2, 1)
    refine_geometry: bool = True
    chunk_rows: int = 32

    def __post_init__(self):
        if not isinstance(self.levels, (tuple, list)) or not self.levels:
            raise ValueError("levels must contain positive integer spacings")
        for size in (self.chunk_rows, self.window, *self.levels):
            if not isinstance(size, Integral) or isinstance(size, bool) or size < 1:
                raise ValueError("levels, window and chunk_rows must be positive integers")
        if self.window % 2 == 0:
            raise ValueError("window must be odd")
        positive = ("max_abs_m", "increment_m", "sigma_xy_px", "layer_px", "optical_thickness")
        other = ("noise_sd", "detector_sigma_px", "smooth_weight", "radiance_weight",
                 "lr_z", "lr_gray")
        for key in positive + other:
            value = getattr(self, key)
            if (not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value)
                    or value < 0 or (key in positive and value == 0)):
                raise ValueError(f"invalid value for {key}")
        if not all(isinstance(x, bool) for x in (self.refine_geometry, self.adaptive)):
            raise ValueError("refine_geometry and adaptive must be booleans")


def _sample(images, angles, z):
    """Gather observations at hypotheses, for initialization only."""
    v, h, w = images.shape
    x = np.arange(w) - (w - 1) / 2
    y = np.arange(h).reshape(h, 1)
    samples = []
    for i in range(v):
        a = math.radians(angles[i])
        u = x * math.cos(a) - z * math.sin(a) + (w - 1) / 2
        yy, uu = np.broadcast_arrays(y, u)
        samples.append(map_coordinates(images[i], (yy, uu), order=3, mode="nearest"))
    return np.stack(samples)


def _sweep(images, angles, gsd, opt):
    # Sample variance across cameras, aggregated spatially. No external
    # height prior. A soft estimate keeps ambiguous minima from flipping.
    intervals = math.ceil(opt.max_abs_m / opt.increment_m)
    planes = np.linspace(-opt.max_abs_m, opt.max_abs_m, 2 * intervals + 1) / gsd
    # Cubic sampling changes the variance of additive sensor noise with
    # subpixel phase. Estimate this gain from a unit impulse, independent
    # of the observed scene, so a half-pixel shift has no noise advantage.
    impulse = np.zeros(33)
    impulse[16] = 1
    phase = np.linspace(0, 1, 257)
    taps = map_coordinates(impulse, [np.arange(4, 29) + phase[:, None]], order=3)
    noise_gain = (taps**2).sum(axis=1)
    x = np.arange(images.shape[2]) - (images.shape[2] - 1) / 2
    a = np.deg2rad(angles)[:, None, None]
    costs = []
    for group in np.array_split(planes, math.ceil(len(planes) / 12)):
        samples = _sample(images, angles, group[:, None, None])
        u = x * np.cos(a) - group[None, :, None] * np.sin(a) + (len(x) - 1) / 2
        gain = np.interp(u % 1, phase, noise_gain).mean(axis=0)
        cost = samples.var(axis=0, ddof=1) - opt.noise_sd**2 * gain[:, None, :]
        costs.append(uniform_filter(cost, (1, opt.window, opt.window)))
    volume = np.concatenate(costs, axis=0)
    temperature = max(opt.noise_sd**2, 1e-7) * 8 / (opt.window**2 * (len(angles) - 1))
    excess = volume - volume.min(axis=0)
    posterior = np.exp(-excess / temperature)
    z = (planes[:, None, None] * posterior).sum(axis=0) / posterior.sum(axis=0)
    # Extra matching cost of requiring a whole neighborhood to agree
    # on one unknown height, minimized over all candidate heights.
    radius = 0.8 * opt.window
    gap = gaussian_filter(excess, (0, radius, radius)).min(axis=0)
    return gaussian_filter(z, 0.9), torch.tensor(4 * gap / temperature, dtype=torch.float32)


def _kernel(sigma, radius):
    p = torch.arange(-radius, radius + 1, dtype=torch.float32)
    g = torch.exp(-0.5 * (p / sigma).square())
    return g / g.sum()


class _Splat:
    """Project thin horizontal Gaussian discs and accumulate sorted ray layers."""

    def __init__(self, h, w, angles, opt):
        self.opt = opt
        self.h, self.w = h, w
        a = torch.deg2rad(torch.tensor(angles, dtype=torch.float32)).view(-1, 1, 1)
        self.c, self.s = a.cos(), a.sin()
        self.x = torch.arange(w, dtype=torch.float32) - (w - 1) / 2
        self.row = torch.arange(h).view(1, h, 1, 1) * w
        self.offset = torch.arange(-2, 3)
        self.vertical = _kernel(opt.sigma_xy_px, 2).view(1, 1, 5, 1)
        if opt.detector_sigma_px:
            g = _kernel(opt.detector_sigma_px, math.ceil(3 * opt.detector_sigma_px))
            self.psf = torch.outer(g, g)[None, None]
        else:
            self.psf = None

    def _mass(self, z, value):
        # A disc at constant z projects with sigma_u = sigma_xy * cos(a).
        # At fixed u the ray coordinate d=(u-cx)*tan(a)+z/cos(a) increases
        # with z. Interpolate optical thickness between adjacent z planes.
        h, w = z.shape
        center = self.x * self.c - z * self.s + (w - 1) / 2
        col = center.round().long()[..., None] + self.offset
        dx = (col - center[..., None]) / (self.opt.sigma_xy_px * self.c[..., None])
        kernel = torch.exp(-0.5 * dx.square()) * ((col >= 0) & (col < w))
        pix = col.clamp(0, w - 1) + self.row[:, :h]
        scaled = z / self.opt.layer_px
        top = math.ceil(float(scaled.detach().max()) + 0.5)
        layer = top - scaled - 0.5
        near = layer.floor().long()
        count = int(near.max()) + 2
        fraction = (layer - near)[None, ..., None]
        idx = pix + (h * w) * near[None, ..., None]
        idx = torch.cat((idx, idx + h * w), dim=-1).flatten(1)
        strength = torch.cat((kernel * (1 - fraction), kernel * fraction), dim=-1)

        def deposit(data):
            bins = data.new_zeros(len(self.c), count * h * w)
            return bins.scatter_add_(1, idx, data.flatten(1)).view(-1, count, h, w)

        volume = torch.stack((deposit(strength), deposit(strength * value[None, ..., None])))
        # Separable vertical footprint, applied to both mass and radiance.
        blurred = F.conv2d(volume.view(-1, 1, h, w), self.vertical, padding=(2, 0))
        return (blurred.view_as(volume) * self.opt.optical_thickness).unbind()

    def __call__(self, z, value, *, camera=True):
        tau, energy = self._mass(z, value)
        # exp(-sum of preceding optical thicknesses) is the front-to-back
        # transmittance. Normalize by hit probability to exclude background.
        prefix = torch.cumsum(tau, dim=1)
        # (1-exp(-tau))/tau has a removable singularity at zero.
        absorption = torch.where(tau < 1e-4, 1 - tau / 2,
                                 -torch.expm1(-tau) / tau.clamp_min(1e-4))
        weight = torch.exp(tau - prefix) * absorption
        opacity = -torch.expm1(-prefix[:, -1])
        image = (weight * energy).sum(1) / opacity.clamp_min(1e-8)
        if camera and self.psf is not None:
            p = self.psf.shape[-1] // 2
            image = F.conv2d(F.pad(image[:, None], (p, p, p, p), mode="replicate"), self.psf)[:, 0]
        return image, opacity

    def strips(self):
        halo = 2 + (self.psf.shape[-1] // 2 if self.psf is not None else 0)
        for first in range(0, self.h, self.opt.chunk_rows):
            end = min(first + self.opt.chunk_rows, self.h)
            start = max(first - halo, 0)
            yield (slice(first, end), slice(start, min(self.h, end + halo)),
                   slice(first - start, end - start))


def _resize(data, h, w):
    if data.shape == (h, w):
        return data
    return F.interpolate(data[None, None], size=(h, w), mode="bicubic",
                         align_corners=False)[0, 0]


def _structure(intensity, gap, opt):
    if not opt.adaptive:
        return torch.ones_like(intensity)
    # Scale the strength of regularization by local image structure.
    # Use the full image, with no shape segmentation or target coordinates.
    dy, dx = np.gradient(gaussian_filter(intensity.numpy(), 0.8))
    energy = gaussian_filter(dx**2 + dy**2, opt.window * 0.4)
    ratio = energy / max(float(np.median(energy)), 1e-10)
    return 1 / (1 + (torch.from_numpy(ratio) / 2)**2 + gap.square())


def _regularizer(z, weights):
    # Robust smoothness in slope and curvature, invariant to a height offset.
    def penalty(d, weight):
        return (weight * torch.sqrt(d.square() + 0.04**2)).mean()
    total = 0.
    for i in (0, 1):
        n = z.shape[i]
        pair = (weights.narrow(i, 0, n - 1) + weights.narrow(i, 1, n - 1)) * 0.5
        center = weights.narrow(i, 1, n - 2)
        total = total + 0.5 * penalty(z.diff(dim=i), pair)
        total = total + penalty(z.diff(n=2, dim=i), center.sqrt())
    return total


def _optimize(images, render, start, gray, weights, maximum, steps, opt):
    h, w = start.shape
    # Keep a fixed sensor interval whose rays have local support at every
    # sweep height. No height-dependent masking of large residuals.
    bound = (w - 1) / 2 * render.c - maximum * render.s.abs() - 2
    inside = render.x.abs() <= bound.clamp_min(0.5)
    count = h * inside.sum()
    color = torch.nn.Parameter(gray)
    state = start
    warmup = steps // 10
    stages = [(0, warmup)]
    for i, scale in enumerate(opt.levels):
        n = steps - warmup
        length = n * (i + 1) // len(opt.levels) - n * i // len(opt.levels)
        stages.append((scale, length))

    for scale, length in stages:
        if not length:
            continue
        geometry = bool(scale and opt.refine_geometry)
        groups = [{"params": [color], "lr": opt.lr_gray}]
        if geometry:
            delta = torch.nn.Parameter(start.new_zeros(math.ceil(h / scale), math.ceil(w / scale)))
            groups.append({"params": [delta], "lr": opt.lr_z})
        adam = torch.optim.Adam(groups)
        for step in range(length):
            decay = 0.55 + 0.45 * math.cos(math.pi * step / length)
            for group, lr in zip(adam.param_groups, (opt.lr_gray, opt.lr_z)):
                group["lr"] = decay * lr
            adam.zero_grad(set_to_none=True)
            if geometry:
                field = (state + _resize(delta, h, w)).clamp(-maximum, maximum)
                # Accumulate independent strip gradients on a proxy leaf.
                # Propagate their sum through the coarse grid exactly once.
                z = field.detach().requires_grad_(True)
            else:
                z = state
            for out, source, crop in render.strips():
                prediction, _ = render(z[source], color[source])
                error = prediction[:, crop] - images[:, out]
                ((error.square() * inside).sum() / count).backward()
            if geometry:
                (opt.smooth_weight * _regularizer(z, weights)).backward()
                field.backward(z.grad)
            if opt.radiance_weight:
                roughness = sum(color.diff(dim=i).square().mean() for i in (0, 1))
                (opt.radiance_weight * roughness).backward()
            adam.step()
            with torch.no_grad():
                color.clamp_(0, 1)
        if geometry:
            state = (state + _resize(delta.detach(), h, w)).clamp(-maximum, maximum)
    return state, color.detach()


def _fit(images, angles, gsd, steps, seed, opt):
    _, h, w = images.shape
    sweep, gap = _sweep(images, angles, gsd, opt)
    intensity = _sample(images, angles, sweep).mean(axis=0)
    target = torch.tensor(images, dtype=torch.float32)
    initial = torch.tensor(sweep, dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    gray = torch.tensor(intensity, dtype=torch.float32)
    weights = _structure(gray, gap, opt)
    gray += torch.randn(gray.shape, generator=generator, dtype=gray.dtype) * 0.0001
    render = _Splat(h, w, angles, opt)
    with torch.enable_grad():
        z, gray = _optimize(target, render, initial, gray.clamp(0, 1), weights,
                            opt.max_abs_m / gsd, steps, opt)
    with torch.no_grad():
        nadir = _Splat(h, w, [0.], opt)
        mean, opacity = nadir(z, z, camera=False)
        frozen, _ = nadir(initial, initial, camera=False)
        fitted = torch.empty_like(target)
        for out, source, crop in render.strips():
            fitted[:, out] = render(z[source], gray[source])[0][:, crop]
        return dict(mean_m=(gsd * mean[0]).numpy(), opacity=opacity[0].numpy(),
                    fitted=fitted.numpy(), init_m=(gsd * initial).numpy(),
                    init_mean_m=(gsd * frozen[0]).numpy(), centers_m=(gsd * z).numpy())


def fit_scene(images, angles_deg, gsd_m, *, steps=100, seed=0, device="cpu", **options):
    """Fit floating grayscale [V,H,W] on CPU. All heights are in metres.

    u = (x cos(a) - z sin(a)) / gsd_m + (W-1)/2 and y points down.
    Use observations on the unit gray scale, with noise_sd in those units.
    init_m is the plane sweep. init_mean_m applies the nadir splat to that
    same initialization. centers_m and mean_m are the corresponding final
    center heights and composited nadir heights. fitted preserves view order.
    See _Options for the full keyword list, including refine_geometry=False.
    """
    opt = _Options(**options)
    if torch.device(device).type != "cpu":
        raise ValueError("pyramid is a CPU solver")
    previous = torch.get_num_threads()
    try:
        if previous > 3:
            torch.set_num_threads(3)
        if isinstance(images, torch.Tensor):
            if images.device.type != "cpu":
                raise ValueError("images must reside on CPU")
            images = images.detach().numpy()
        data = np.asarray(images)
        angles = np.asarray(angles_deg, dtype=np.float64)
        if (data.ndim != 3 or not np.issubdtype(data.dtype, np.floating)
                or not np.isfinite(data).all()):
            raise ValueError("expected finite floating grayscale [V,H,W]")
        if min(data.shape[1:]) < 4:
            raise ValueError("images must be at least 4 x 4")
        if (angles.shape != (len(data),) or not (np.abs(angles) < 90).all()
                or np.unique(angles).size < 2):
            raise ValueError("need at least two distinct view angles in (-90,90)")
        if (not isinstance(gsd_m, Real) or isinstance(gsd_m, bool)
                or not math.isfinite(gsd_m) or gsd_m <= 0):
            raise ValueError("gsd_m must be finite and positive")
        if (not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 0
                or not isinstance(seed, Integral) or isinstance(seed, bool)):
            raise ValueError("steps must be a nonnegative integer and seed an integer")
        return _fit(data.astype(np.float64), angles.tolist(), float(gsd_m), int(steps), int(seed), opt)
    finally:
        if previous > 3:
            torch.set_num_threads(previous)
