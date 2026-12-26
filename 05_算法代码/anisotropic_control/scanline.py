"""Separate per-row visibility from a fixed detector response. CPU only."""
from numbers import Integral
import math

import numpy as np
import torch
from torch.nn.functional import pad

from relief_update import relief_update as old

VARIANTS = ("legacy", "line", "sensor")


def _kernel_sum(x, axis, side):
    # Integer samples of the old compact Gaussian have only three nonzero taps.
    if axis == 1:
        p = pad(x, (0, 0, 1, 1))
        return x + side*(p[:, :-2] + p[:, 2:])
    p = pad(x, (1, 1))
    return x + side*(p[:, :, :-2] + p[:, :, 2:])


class _Rows(old._Splat):
    """Use the original depth bins and optical compositing on 1-D footprints."""
    def __init__(self, slopes, sources, sigma, variant):
        super().__init__(slopes, sources, sigma)
        self.sensor = variant == "sensor"
        self.have = sources
        self.side = math.exp(-.5/sigma**2)

    def footprint(self, z):
        # No fractional row index, no competition between adjacent scanlines.
        x = self.project(z)[..., 0]
        left = x.floor().long()
        if self.sensor:
            ix = torch.stack((left, left+1), -1)
            frac = x-left
            weights = torch.stack((1.-frac, frac), -1)
        else:
            ix = left[..., None]+self.taps
            d = (ix-x[..., None]).abs()
            edge = ((2-d)*2).clamp(0., 1.)
            weights = torch.exp(-.5*(d/self.sigma).square())*(edge.square()*(3-2*edge))
            weights = weights/weights.sum(-1, keepdim=True)
        valid = (ix >= 0) & (ix < self.n) & self.source[None, :, None]
        index = ix.clamp(0, self.n-1)+self.n*self.grid[..., 1, None].long()
        return index, weights*valid

    def render(self, z, color):
        # A fixed row reference cancels analytically at nonempty pixels.
        # The centred evaluation preserves a constant row exactly, including
        # the derivative. At an empty native ray it defines a finite extension.
        count = self.have.sum(1, keepdim=True)
        first = color[:, :1]
        centre = first+((color-first)*self.have).sum(1, keepdim=True)/count.clamp_min(1)
        image, opacity, mass = super().render(z, color-centre)
        image = image+centre[None]
        known = (count > 0).to(z.dtype)[None].expand_as(image)
        axes = (2, 1) if self.sensor else (1,)
        for axis in axes:
            denom = _kernel_sum(known, axis, self.side)
            numerator = _kernel_sum(image*known, axis, self.side)
            image = numerator/denom.clamp_min(1.e-12)
            known = (denom > 0).to(image.dtype)
        # Diagnostics refer to the pre-PSF visibility grid only.
        return image, opacity, mass


def _geometry(slopes, n):
    s = old._array(slopes, "slopes")
    if (s.shape not in ((2, 2), (2, n, n, 2)) or not np.isfinite(s).all()
            or np.any(s[..., 1] != 0.)):
        raise ValueError("strictly horizontal projection required in both cameras")
    return s


def _operator(method, slopes, have, sigma):
    if method == "legacy":
        return old._Splat(slopes, have, sigma)
    if method not in VARIANTS:
        raise ValueError("expected legacy, line or sensor")
    return _Rows(slopes, have, sigma, method)


def render(height_m, gray, slopes, gsd_m=2., *, method="line", sigma_px=.60):
    """Differentiable torch input [N,N] in metres, returns [2,N,N] sensor image.

    CPU float32/float64; use complete finite grids. Derivatives are with respect
    to height and gray, not calibration. Opacity and mass are before postfilter.
    """
    if (not isinstance(height_m, torch.Tensor) or not isinstance(gray, torch.Tensor)
            or height_m.device.type != "cpu" or gray.device.type != "cpu"
            or height_m.dtype not in (torch.float32, torch.float64) or height_m.dtype != gray.dtype
            or height_m.ndim != 2 or height_m.shape != gray.shape
            or height_m.shape[0] != height_m.shape[1] or not 8 <= len(gray) <= 256
            or not torch.isfinite(height_m).all() or not torch.isfinite(gray).all()
            or not .35 <= sigma_px <= .85 or not math.isfinite(gsd_m) or gsd_m <= 0.
            or (60/gsd_m+4)*height_m.numel() > 2_500_000
            or float(height_m.detach().abs().max()) > 60.):
        raise ValueError("check finite CPU grids, scale, height range and kernel width")
    s = torch.tensor(_geometry(slopes, len(gray)), dtype=height_m.dtype)
    model = _operator(method, s, torch.ones_like(gray, dtype=torch.bool), sigma_px)
    return model.render(height_m/gsd_m, gray)


def _penalty(residual):
    return .045**2*((1 + (residual/.045).square()).sqrt()-1)


def _fit(images, init, slopes, pitch, method, steps):
    # The original zero-step call fixes support, visibility eligibility, exposure
    # and detector weights for every candidate. These do not change with z.
    base = old.refine(images, init, slopes, pitch, steps=0)
    n = len(base["init_m"])
    s = torch.tensor(_geometry(slopes, n), dtype=torch.float32)
    data = old._array(images, "images")
    observed = torch.from_numpy(np.isfinite(data))
    have = torch.from_numpy(np.isfinite(base["init_m"]))
    active = torch.from_numpy(base["valid"])
    images = torch.tensor(np.nan_to_num(data), dtype=torch.float32)
    z0 = torch.tensor(np.nan_to_num(base["init_m"])/pitch, dtype=torch.float32)
    model = _operator(method, s, have, .60)
    sampled, ok = old._sample(images, observed, model.project(z0))
    gain = torch.from_numpy(base["gain"])[:, None, None]
    bias = torch.from_numpy(base["bias"])[:, None, None]
    target = (images*gain+bias)*observed
    gray = ((sampled*gain+bias)*ok).sum(0)/ok.sum(0).clamp_min(1.e-6)
    gray[ok.sum(0) == 0] = .5
    gray.clamp_(-.5, 1.5).requires_grad_()
    z = z0.clone().requires_grad_()
    rays = (torch.from_numpy(base["opacity"])/.6).clamp(max=1.)*observed
    anchor, curvature, gamma = .00020, .00065, .025

    def photo(y):
        return .5*(rays*_penalty(y-target)).sum()

    with torch.no_grad():
        start = photo(model.render(z, gray)[0])
        initial_gray = gray.clone()

    if steps and active.any():
        q, lap = old._solve_axis(n)
        contrast = sum((v.diff(dim=i).square().mean() for v in target for i in (0, 1)))/4
        sensitivity = max(.001, float(contrast))*float(s.double().square().sum(-1).mean())
        scale = max(.0001, 1.8*sensitivity)
        inv_z = (scale + anchor + curvature*lap.square()).reciprocal()
        inv_gray = ((-.36*lap).exp()+gamma*lap+.06).reciprocal()

        def solve(x, operator):
            return q.T @ ((q @ x @ q.T)*operator) @ q

        vz, vg = torch.zeros_like(z), torch.zeros_like(gray)
        for _ in range(steps):
            z.grad = gray.grad = None
            loss = anchor*.5*(z-z0).square().sum() + curvature*old._bend(z, have)
            loss = loss+photo(model.render(z, gray)[0])
            loss = loss + .5*gamma*sum(gray.diff(dim=d).square().sum() for d in (0, 1))
            loss.backward()
            with torch.no_grad():
                vg.mul_(.30).add_(solve(gray.grad, inv_gray), alpha=-.68)
                gray.add_(vg.clamp(-.12, .12)).clamp_(-.5, 1.5)
                vz.mul_(.62).add_(solve(z.grad*active, inv_z), alpha=-.42)
                shift = (z-z0+vz.clamp(-.30, .30)).clamp(-2.5/pitch, 2.5/pitch)
                z.copy_((z0+shift*active).clamp(-60/pitch, 60/pitch))
    with torch.no_grad():
        signal, opacity, mass = model.render(z, gray)
        norm = .5*rays.sum().clamp_min(1.e-9)
        delta = (z-z0).numpy().astype(float)*pitch
        delta[~base["valid"]] = 0.
        height = (base["init_m"]+delta).clip(-60., 60.)
        if not np.isfinite(height[have.numpy()]).all() or not torch.isfinite(signal).all():
            raise ArithmeticError("nonfinite fit")
        return dict(init_m=base["init_m"], residual_m=height, delta_m=height-base["init_m"],
                    gain=base["gain"], bias=base["bias"], valid=base["valid"],
                    fitted=((signal-bias)/gain).numpy(), ray_weight=rays.numpy(),
                    opacity_native=opacity.numpy(), mass_native=mass.numpy(),
                    initial_gray=initial_gray.numpy(), gray=gray.numpy(),
                    photo_start=float(start/norm), photo_end=float(photo(signal)/norm))


def refine(images, residual_init_m, slopes, gsd_m=2., *, method="line", steps=40, device="cpu"):
    """Refine local residual height. Two strictly horizontal views, no vertical motion."""
    if (str(device) != "cpu" or not isinstance(steps, Integral)
            or isinstance(steps, bool) or steps < 0):
        raise ValueError("single-thread CPU and nonnegative steps required")
    old_threads = torch.get_num_threads()
    try:
        if old_threads != 1:
            torch.set_num_threads(1)
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast("cpu", enabled=False):
            return _fit(images, residual_init_m, slopes, gsd_m, method, int(steps))
    finally:
        if old_threads != 1:
            torch.set_num_threads(old_threads)
