"""Local orthographic Gaussian splatting for small grayscale terrain patches.

One axis-aligned 3-D Gaussian per horizontal grid cell. Its z, gray value and
peak opacity are learned, shared by every camera. Coordinates inside the
renderer are in grid pitches, including z. Only fit_scene converts to metres.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np
import torch


@dataclass(frozen=True)
class _Options:
    chunk_rows: int = 16
    smooth_weight: float = 0.002
    lr_z: float = 0.08
    lr_gray: float = 0.08
    lr_opacity: float = 0.02
    sigma_xy_px: float = 0.45
    sigma_z_px: float = 0.18
    init_opacity_logit: float = 0.85
    background: float | None = None

    def __post_init__(self):
        if (not isinstance(self.chunk_rows, Integral) or isinstance(self.chunk_rows, bool)
                or self.chunk_rows < 1):
            raise ValueError("chunk_rows must be a positive integer")
        for name in ("lr_z", "lr_gray", "lr_opacity", "smooth_weight"):
            value = getattr(self, name)
            if not isinstance(value, Real) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for sigma in (self.sigma_xy_px, self.sigma_z_px):
            if not isinstance(sigma, Real) or not math.isfinite(sigma) or sigma <= 0:
                raise ValueError("Gaussian standard deviations must be finite and positive")
        if not math.isfinite(self.init_opacity_logit):
            raise ValueError("init_opacity_logit must be finite")
        if self.background is not None and not 0 <= self.background <= 1:
            raise ValueError("background must be in [0, 1]")


_DEFAULTS = _Options()
_RADIUS = 2  # Truncate projected footprints at 2.5 pixels on each axis.
_TILE = 4


@dataclass(frozen=True)
class _Strip:
    region: slice
    ids: torch.Tensor
    vertical: torch.Tensor
    columns: torch.Tensor
    x: torch.Tensor
    options: _Options


def _project(x, z, angle_deg, cx, opt=_DEFAULTS):
    """Return u in pixels, near-positive depth and projected horizontal variance."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    var_u = (opt.sigma_xy_px * c)**2 + (opt.sigma_z_px * s)**2
    return x * c - z * s + cx, x * s + z * c, var_u


def _weights(alpha):
    """Exclusive front-to-back transmittance times alpha, along the last axis."""
    through = (1 - alpha[..., :-1]).cumprod(dim=-1)
    return alpha * torch.cat((torch.ones_like(alpha[..., :1]), through), dim=-1)


def _statistics(weights, heights):
    """Heights are sorted near to far. The background carries no height."""
    opacity = weights.sum(dim=-1)
    mass = opacity.clamp_min(1e-6)
    mean = (weights * heights).sum(dim=-1) / mass
    variance = (weights * (heights - mean[..., None]).square()).sum(dim=-1) / mass
    mid = (weights.cumsum(dim=-1) < 0.5 * opacity[..., None]).sum(dim=-1)
    peak = weights.argmax(dim=-1)

    def select(index):
        return heights.gather(-1, index[..., None]).squeeze(-1)

    result = dict(mean_m=mean, median_m=select(mid), mode_m=select(peak),
                  spread_m=variance.sqrt())
    return {k: v.masked_fill(opacity <= 1e-6, torch.nan) for k, v in result.items()} | {
        "opacity": opacity
    }


def _strips(h, w, rows, device, opt=_DEFAULTS):
    # v = y + cy is an integer, independent of z and camera angle. Every
    # output strip includes sources from the halo, even across chunk borders.
    col = torch.arange(w, device=device)
    padded_w = math.ceil(w / _TILE) * _TILE
    columns = torch.arange(padded_w, device=device, dtype=torch.float32).view(-1, _TILE)
    dy = torch.arange(-_RADIUS, _RADIUS + 1, device=device)
    vertical = torch.exp(-0.5 * (dy.float() / opt.sigma_xy_px).square())
    x = (col.float() - (w - 1) / 2).repeat(dy.numel())
    for start in range(0, h, rows):
        region = slice(start, min(start + rows, h))
        yy = torch.arange(region.start, region.stop, device=device)[:, None] + dy
        ids = yy.clamp(0, h - 1)[..., None] * w + col
        fy = vertical * ((0 <= yy) & (yy < h))
        yield _Strip(region, ids.flatten(1), fy.repeat_interleave(w, dim=1), columns, x, opt)


@torch.no_grad()
def _tile_members(u, depth, columns):
    """Compact a depth-sorted source list into each tile's horizontal extent."""
    rows, count = u.shape
    order = depth.argsort(dim=1, descending=True, stable=True)
    sorted_u, ranks = u.gather(1, order).sort(dim=1)
    margin = _RADIUS + 0.5
    low = (columns[:, 0] - margin).expand(rows, -1).contiguous()
    high = (columns[:, -1] + margin).expand(rows, -1).contiguous()
    start = torch.searchsorted(sorted_u, low)
    stop = torch.searchsorted(sorted_u, high, right=True)
    # No cap on overlapping splats. Only pad to this strip's largest list.
    length = max(1, int((stop - start).max()))
    pos = start[..., None] + torch.arange(length, device=u.device)
    rank = ranks.gather(1, pos.clamp_max(count - 1).flatten(1)).view_as(pos)
    rank = rank.masked_fill(pos >= stop[..., None], count).sort(dim=-1).values
    index = order.gather(1, rank.clamp_max(count - 1).flatten(1)).view_as(pos)
    return index, rank < count


def _render(params, strip, angle_deg, background, *, extract_gsd=None):
    z, gray_logit, opacity_logit = params
    w = z.shape[1]
    u, depth, var_u = _project(strip.x, z.flatten()[strip.ids], angle_deg,
                              (w - 1) / 2, strip.options)
    index, valid = _tile_members(u, depth, strip.columns)

    def pick(values):
        return values.gather(1, index.flatten(1)).view_as(index)

    # Shapes are [row, tile, pixel in tile, contributor]. The gathered
    # coordinates retain gradients even though tile membership is discrete.
    dx = strip.columns[..., None] - pick(u).unsqueeze(2)
    fx = torch.exp((-0.5 / var_u) * dx.square())
    fx = fx.masked_fill(dx.abs() > _RADIUS + 0.5, 0)
    ids = pick(strip.ids)
    peak = 0.995 * opacity_logit.flatten()[ids].sigmoid()
    weights = _weights(fx * (peak * pick(strip.vertical) * valid).unsqueeze(2))

    def crop(pixels):
        return pixels.flatten(1)[:, :w]

    if extract_gsd is not None:
        heights = z.flatten()[ids] * extract_gsd
        stats = _statistics(weights, heights.unsqueeze(2).expand_as(weights))
        return {key: crop(value) for key, value in stats.items()}
    gray = gray_logit.flatten()[ids].sigmoid()
    color = crop((weights * gray.unsqueeze(2)).sum(dim=-1))
    return color + (1 - crop(weights.sum(dim=-1))) * background


def _initialize(images, angles, seed, opt):
    # Reproject the most nearly vertical view(s) onto a flat initial grid.
    _, h, w = images.shape
    angle = min(map(abs, angles))
    cx = (w - 1) / 2
    col = torch.arange(w, device=images.device, dtype=images.dtype)
    u = (col - cx) * math.cos(math.radians(angle)) + cx
    left = u.floor().long()
    right = (left + 1).clamp_max(w - 1)
    nearest = [i for i, a in enumerate(angles) if abs(a) == angle]
    ref = images[nearest].mean(dim=0)
    gray = torch.lerp(ref[:, left], ref[:, right], u - left)
    gen = torch.Generator().manual_seed(int(seed))
    z = 0.01 * torch.randn(h, w, generator=gen, dtype=images.dtype).to(images.device)
    params = tuple(torch.nn.Parameter(t) for t in (
        z, torch.logit(gray.clamp(0.02, 0.98)), torch.full_like(z, opt.init_opacity_logit)
    ))
    # A neutral sheet behind the nominal z=0 footprint limits dark gaps
    # between small splats. The one gray value is fixed before optimization.
    if opt.background is None:
        level = gray.median()
        backgrounds = [level * ((col - cx).abs() <= 0.5 * w * math.cos(math.radians(a)))
                       for a in angles]
    else:
        backgrounds = [opt.background] * len(angles)
    return params, backgrounds


@torch.enable_grad()
def _fit(images, angles, gsd, steps, seed, opt):
    _, h, w = images.shape
    strips = list(_strips(h, w, opt.chunk_rows, images.device, opt))
    params, backgrounds = _initialize(images, angles, seed, opt)
    z, gray, opacity = params
    adam = torch.optim.Adam([
        {"params": [z], "lr": opt.lr_z},
        {"params": [gray], "lr": opt.lr_gray},
        {"params": [opacity], "lr": opt.lr_opacity},
    ])
    for _ in range(steps):
        adam.zero_grad(set_to_none=True)
        for i, angle in enumerate(angles):
            for strip in strips:
                prediction = _render(params, strip, angle, backgrounds[i])
                residual = prediction - images[i, strip.region]
                # Full-batch MSE gradient, releasing each strip's graph immediately.
                (residual.square().sum() / images.numel()).backward()
        if opt.smooth_weight:
            penalty = z.diff(dim=0).square().mean() + z.diff(dim=1).square().mean()
            (opt.smooth_weight * penalty).backward()
        adam.step()

    with torch.no_grad():
        fitted = torch.empty_like(images)
        result = {}
        for strip in strips:
            region = strip.region
            for i, angle in enumerate(angles):
                fitted[i, region] = _render(params, strip, angle, backgrounds[i])
            stats = _render(params, strip, 0.0, 0., extract_gsd=gsd)
            for key, value in stats.items():
                result.setdefault(key, []).append(value)
        arrays = {k: torch.cat(v, dim=0).cpu().numpy() for k, v in result.items()}
        arrays["fitted"] = fitted.cpu().numpy()
        return arrays


def fit_scene(images, angles_deg, gsd_m, *, steps=100, seed=0, device="cpu", **options):
    """Fit [view,H,W] floating grayscale in [0,1] using only the supplied images.

    For positive angles the camera is toward +x. Local x goes right, y down,
    z up. The principal point is ((W-1)/2,(H-1)/2), gsd_m is metres/pixel.
    Return float32 NumPy arrays mean_m, median_m, mode_m, spread_m, opacity
    on the nadir grid and fitted in input view order. Mode means the center
    with the largest compositing weight. See _Options for keyword arguments.
    """
    opt = _Options(**options)
    if (not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 0
            or not isinstance(seed, Integral) or isinstance(seed, bool)):
        raise ValueError("steps must be a nonnegative integer and seed an integer")
    if (not isinstance(gsd_m, Real) or isinstance(gsd_m, bool)
            or not math.isfinite(gsd_m) or gsd_m <= 0):
        raise ValueError("gsd_m must be finite and positive")
    old_threads = torch.get_num_threads()
    if old_threads > 3:
        torch.set_num_threads(3)
    try:
        if isinstance(images, np.ndarray):
            images = np.ascontiguousarray(images)
        data = torch.as_tensor(images, device=device).detach()
        if data.ndim != 3 or min(data.shape) < 2 or not data.is_floating_point():
            raise ValueError("expected floating [view,H,W] with all dimensions >= 2")
        if not (torch.isfinite(data) & (data >= 0) & (data <= 1)).all():
            raise ValueError("grayscale images must be finite in [0, 1]")
        angles = np.asarray(angles_deg, dtype=np.float64)
        if (angles.shape != (data.shape[0],) or not (np.abs(angles) < 90).all()
                or np.unique(angles).size < 2):
            raise ValueError("need one angle per view in (-90, 90) and two distinct views")
        return _fit(data.float(), angles.tolist(), float(gsd_m), int(steps), seed, opt)
    finally:
        if old_threads > 3:
            torch.set_num_threads(old_threads)
