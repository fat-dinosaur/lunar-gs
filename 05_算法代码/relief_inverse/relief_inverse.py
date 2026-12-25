"""Two-view inverse warping in the frozen relief_update coordinate system.

Inputs and outputs use the same units and conventions. The forward module
is used for common support and a final diagnostic, never for training.
"""
from numbers import Integral

import numpy as np
import torch

from relief_update import relief_update as ref


def _weights(x, kind):
    """Cardinal interpolators on pixel centres. x can have arbitrary shape."""
    left = x.floor()
    t = x-left
    if kind == "linear":
        return left.long(), torch.stack((1-t, t), dim=-1)
    if kind == "cubic":
        # Keys a=-1/2: reproduces ramps; central slope at integer knots.
        return left.long()-1, torch.stack((-.5*t*(1-t).square(),
                1-t.square()*(2.5-1.5*t), .5*t+2*t.square()-1.5*t.pow(3),
                -.5*t.square()*(1-t)), dim=-1)
    if kind == "sinc":
        # Normalized Lanczos-3. Double precision avoids cancellation in
        # sinc's derivative near the origin; limit at a knot is finite.
        d = t.double()[..., None]-torch.arange(-2, 4, device=x.device)
        taps = torch.sinc(d)*torch.sinc(d/3)
        return left.long()-2, (taps/taps.sum(-1, keepdim=True)).to(x.dtype)
    raise ValueError("unknown interpolation kernel")


def _pull(frames, uv, kind):
    """Sample two detector planes at [2,points,2] continuous east/south uv."""
    n = frames.shape[-1]
    ij, w = _weights(uv, kind)
    taps = ij[..., None] + torch.arange(w.shape[-1], device=frames.device)
    col, row = taps.clamp(0, n-1).unbind(dim=-2)
    wx, wy = w.unbind(dim=-2)
    indices = row[..., :, None]*n + col[..., None, :]
    block = frames.flatten(1).gather(1, indices.flatten(1)).view_as(indices)
    return ((block*wx[..., None, :]).sum(-1)*wy).sum(-1)


def _can_sample(observed, uv, reach, extra=0):
    """All taps finite and on the detector for the entire update box."""
    n = observed.shape[-1]
    lo = (uv-reach).floor().long()-extra
    hi = (uv+reach).floor().long()+1+extra
    inside = ((lo >= 0) & (hi < n)).all(-1)
    if bool(observed.all()):
        return inside
    count = (~observed).int().cumsum(1).cumsum(2)
    count = torch.nn.functional.pad(count, (1, 0, 1, 0)).flatten(1)
    x0, y0 = lo.clamp(0, n).unbind(-1)
    x1, y1 = (hi+1).clamp(0, n).unbind(-1)
    def at(x, y):
        return count.gather(1, y*(n+1)+x)
    holes = at(x1, y1)-at(x1, y0)-at(x0, y1)+at(x0, y0)
    return inside & (holes == 0)


def _rho(x):
    return .045**2*((1 + (x/.045).square()).sqrt()-1)


class _Pair:
    def __init__(self, target, obs, uv, reach, rays, kernel):
        self.kernel = kernel
        self.frames = target
        if kernel == "quad":
            self.offsets = target.new_tensor([[-.25, -.25], [-.25, .25],
                                              [.25, -.25], [.25, .25]])
            reach = reach+.25
        else:
            self.offsets = None
        self.ok = _can_sample(obs, uv, reach).all(0)
        self.use_high = None
        if kernel in ("cubic", "sinc"):
            extra = 1 if kernel == "cubic" else 2
            high = _can_sample(obs, uv, reach, extra).all(0)
            # Use the same polynomial for both views. Avoid switching
            # kernels as the optimizer moves inside its allowed interval.
            if bool((self.ok & ~high).any()):
                self.use_high = high
        # Detector weights are sampled only at the initial projection.
        self.weight = _pull(rays, uv, "linear") * self.ok[None]

    def sample(self, uv):
        if self.kernel == "quad":
            # Four quarter-pixel samples, constant height per ground cell.
            points = uv[:, :, None, :] + self.offsets
            return _pull(self.frames, points.flatten(1, 2), "linear").view(2, -1, 4)
        values = _pull(self.frames, uv, self.kernel)
        if self.use_high is not None:
            values = torch.where(self.use_high[None], values, _pull(self.frames, uv, "linear"))
        return values[..., None]

    def loss(self, uv, gray=None, difference=False):
        value = self.sample(uv)
        first, second = value.unbind()
        if gray is None:
            # Equal-weight minimum over one free shared intensity, attained
            # at the midpoint for the symmetric convex pseudo-Huber loss.
            residual = (first-second) * (1. if difference else .5)
            loss = _rho(residual).mean(-1)
            return (self.weight.mean(0)*loss).sum()
        error = value-gray.reshape(1, -1, 1)
        return .5*(self.weight*_rho(error).mean(-1)).sum()


def _fit(images, init, slopes, gsd, steps, options, method, kernel, mismatch):
    # Delegate validation, initialization, gain and the eligibility rule to
    # the actual frozen code. This call does zero optimization iterations.
    base = ref.refine(images, init, slopes, gsd, steps=0, **options)
    n = len(base["init_m"])
    images = ref._array(images, "images")
    observed = torch.from_numpy(np.isfinite(images))
    images = torch.tensor(np.nan_to_num(images), dtype=torch.float32)
    slope = torch.tensor(ref._array(slopes, "slopes"), dtype=torch.float32)
    z0 = torch.tensor(np.nan_to_num(base["init_m"])/gsd, dtype=torch.float32)
    have = torch.from_numpy(np.isfinite(base["init_m"]))
    active = torch.from_numpy(base["valid"])
    model = ref._Splat(slope, have, options["sigma_px"])
    uv0 = model.project(z0)
    sampled, ok = ref._sample(images, observed, uv0)
    gain = torch.from_numpy(base["gain"])[:, None, None]
    bias = torch.from_numpy(base["bias"])[:, None, None]
    target = (images*gain+bias)*observed
    rays = (torch.from_numpy(base["opacity"])/.6).clamp(max=1.)*observed
    movement = options["max_update_m"]/gsd
    bound = options["max_abs_m"]/gsd
    reach = model.slope.abs()*movement
    pair = _Pair(target, observed, uv0, reach, rays, kernel)
    if mismatch:
        if not bool(observed.all() & have.all()):
            raise ValueError("negative control requires complete synthetic inputs")
        # Disrupt only appearance correspondences. Preserve the geometry,
        # initial exposure, preconditioner and validity of the real pair.
        pair.frames = torch.stack((target[0], target[1].roll(n//3, dims=0)))
    gray = ((sampled*gain+bias)*ok).sum(0)/ok.sum(0).clamp_min(1.e-6)
    gray[ok.sum(0) == 0] = .5
    gray.clamp_(-.5, 1.5).requires_grad_()
    z = z0.clone().requires_grad_()
    photo = options["photo"]
    joint = method == "joint"
    anchor, curvature = options["anchor"], options["curvature"]
    if steps and active.any():
        # Same spectral scaling, momentum and clamping as relief_update.
        q, lap = ref._solve_axis(n)
        contrast = sum((v.diff(dim=i).square().mean() for v in target for i in (0, 1)))/4
        sensitivity = max(.001, float(contrast)) * float(slope.double().square().sum(-1).mean())
        scale = max(.0001, 1.8*sensitivity) if photo else .00005
        inv_z = (scale + anchor + curvature*lap.square()).reciprocal()
        gamma = .025
        inv_gray = ((-.36*lap).exp() + gamma*lap + .06).reciprocal()

        def solve(x, operator):
            return q.T @ ((q @ x @ q.T)*operator) @ q

        vz = torch.zeros_like(z)
        vg = torch.zeros_like(gray)
        for _ in range(steps):
            z.grad = gray.grad = None
            loss = anchor*.5*(z-z0).square().sum() + curvature*ref._bend(z, have)
            if photo:
                loss = loss + pair.loss(model.project(z), gray if joint else None,
                                        method == "difference")
                if joint:
                    loss = loss + .5*gamma*sum(gray.diff(dim=d).square().sum() for d in (0, 1))
            loss.backward()
            with torch.no_grad():
                if photo and joint:
                    vg.mul_(.30).add_(solve(gray.grad, inv_gray), alpha=-.68)
                    gray.add_(vg.clamp(-.12, .12)).clamp_(-.5, 1.5)
                vz.mul_(.62).add_(solve(z.grad*active, inv_z), alpha=-.42)
                shift = (z-z0+vz.clamp(-.30, .30)).clamp(-movement, movement)
                z.copy_((z0+shift*active).clamp(-bound, bound))

    with torch.no_grad():
        values = pair.sample(model.project(z)).mean(-1).view(2, n, n)
        complete = pair.ok.view(n, n)
        if steps and photo and not joint and active.any():
            gray = torch.where(complete, values.mean(0), gray)
        # A forward render is returned only for diagnostic/API parity.
        # No training gradient is taken through either forward pass.
        fitted, opacity, weight, cover, visible = model.render(z, gray, observed)
        fitted = ((fitted-bias)/gain).masked_fill(opacity < 1.e-6, torch.nan)
        delta = (z-z0).numpy().astype(float)*gsd
        delta[~base["valid"]] = 0.
        residual = (base["init_m"]+delta).clip(-options["max_abs_m"], options["max_abs_m"])
        if not np.isfinite(residual[have.numpy()]).all():
            raise FloatingPointError("nonfinite height after optimization")
        usable = base["valid"] & (cover.amin(0).numpy() >= .9) & (visible.amin(0).numpy() >= .18)
        base.update(residual_m=residual, delta_m=residual-base["init_m"], usable=usable,
                    coverage=cover.amin(0).numpy(), coverage_views=cover.numpy(),
                    visibility=visible.numpy(), opacity=opacity.numpy(), image_weight=weight.numpy(),
                    fitted=fitted.numpy(), matched=complete.numpy() & base["valid"],
                    warped=values.masked_fill(~complete, torch.nan).numpy(),
                    inverse_weight=pair.weight.view(2, n, n).numpy())
    return base


def refine(images, residual_init_m, slopes, gsd_m=2.0, *, steps=40, device="cpu",
           anchor=.00020, curvature=.00065, affine=True, photo=True,
           max_abs_m=60., max_update_m=2.5, sigma_px=.60,
           method="pair", kernel="cubic", mismatch=False):
    """Warp [2,N,N] images at ground coordinates + slope * residual_m / gsd_m.

    Use method='pair' for direct stereo or 'joint' to keep a shared trainable
    appearance as in relief_update, 'difference' to use unhalved residuals.
    kernel: cubic, linear, sinc or quad.
    Optional mismatch=True is a synthetic-only wrong-correspondence control.
    All original return fields plus matched, warped and inverse_weight.
    warped is in normalized intensity units on the ground grid. fitted is
    a diagnostic forward projection in the original intensity units.
    NaNs denote missing samples. All units and switches follow relief_update.
    """
    if (method not in ("pair", "joint", "difference")
            or kernel not in ("cubic", "linear", "sinc", "quad")):
        raise ValueError("unsupported inverse method or interpolation kernel")
    if (isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0
            or not isinstance(mismatch, bool)):
        raise ValueError("expected nonnegative integer steps and boolean mismatch")
    if mismatch and (method != "pair" or not photo):
        raise ValueError("the mismatch control is for direct matching only")
    options = dict(device=device, anchor=anchor, curvature=curvature, affine=affine,
                   photo=photo, max_abs_m=max_abs_m, max_update_m=max_update_m, sigma_px=sigma_px)
    old = torch.get_num_threads()
    try:
        if old != 1:
            torch.set_num_threads(1)
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast("cpu", enabled=False):
            return _fit(images, residual_init_m, slopes, gsd_m, int(steps),
                        options, method, kernel, mismatch)
    finally:
        if old != 1:
            torch.set_num_threads(old)
