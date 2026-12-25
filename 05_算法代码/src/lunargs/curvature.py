"""Two-view Gaussian reconstruction with a free-boundary Hessian penalty.

Lengths are in grid pitches internally. No simulator, world labels, surface
references, target dimensions or positional features enter this module.
"""
import math
from numbers import Integral, Real

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from . import pyramid as ref
from . import pyramid_batch as batch


def transfer(cycles_xy, precision, strength, order):
    """Ideal constant weight transfer on an infinite grid, cycles/sample."""
    omega = np.asarray(cycles_xy, dtype=float)
    if (omega.ndim == 0 or omega.shape[-1] != 2 or not np.isfinite(omega).all()
            or not all(np.isfinite(v) and v > 0 for v in (precision, strength))
            or order not in (1, 2)):
        raise ValueError("need frequency vectors, positive coefficients and order 1 or 2")
    rho = (4 * np.sin(np.pi * omega)**2).sum(-1)
    return precision / (precision + strength * rho**order)


def _prior(z, w, order):
    """Half weighted squared norm. Interior stencils, no ghost observations."""
    dx, dy = z.diff(dim=-1), z.diff(dim=-2)
    if order == 1:
        return ((dx.square() * (w[..., 1:] + w[..., :-1])).sum() +
                (dy.square() * (w[:, 1:] + w[:, :-1])).sum()) * .25
    corners = w[..., 1:] + w[..., :-1]
    mixed = .25 * (corners[:, :-1] + corners[:, 1:])
    return .5 * ((dx.diff(dim=-1).square() * w[..., 1:-1]).sum() +
                 (dy.diff(dim=-2).square() * w[:, 1:-1]).sum() +
                 2 * (dx.diff(dim=-2).square() * mixed).sum())


def _dct(n, device):
    k = torch.arange(n, dtype=torch.float64)
    q = (math.pi / n * k[:, None] * (k[None] + .5)).cos() * math.sqrt(2/n)
    q[0] /= math.sqrt(2)
    return q.float().to(device), (2 - 2 * (math.pi / n * k).cos()).float().to(device)


def _guidance(pair, angles, noise, balance):
    # Global gains for the residual only. The raw sweep is never changed.
    med = np.maximum(np.median(pair, axis=(1, 2)), .01)
    gains = np.sqrt(med.prod()) / med if balance else np.ones(2)
    target = pair * gains[:, None, None]
    # Proxy for the Fisher information after eliminating shared intensity.
    # Evaluate horizontal gradients in the images before resampling. Same
    # zero-height warp in both views for a symmetric pair.
    w = pair.shape[2]
    sigma = 2.
    derivative = gaussian_filter(target.mean(0), sigma, order=(0, 1))
    impulse = np.zeros((17, 17))
    impulse[8, 8] = 1.
    taps = gaussian_filter(impulse, sigma, order=(0, 1))
    var = max(noise**2, 1.e-8) * np.sum(gains**2)
    power = gaussian_filter(derivative**2, 4.) - .25 * var * np.sum(taps**2)
    x = np.arange(w) - (w-1)/2
    u = x * np.cos(np.deg2rad(angles[0])) + (w-1)/2
    gx2 = np.stack([np.interp(u, np.arange(w), row) for row in power]).clip(min=0.)
    leverage = np.diff(np.sin(np.deg2rad(angles)))[0]**2
    info = gx2 * leverage / var
    relative = info / max(np.median(info), 1.e-6)
    weight = .003 + .997 / (1 + (relative / 2.0)**6)
    return target, info, weight, gains


class _Descent:
    """Spectrally preconditioned inertial steps for independent scenes."""

    def __init__(self, images, angles, gsd, start, color, opt, order, strength,
                 adaptive, balance, matched_cutoff, scan_anchor):
        device = start.device
        _, h, w = start.shape
        self.max_z = opt.max_abs_m / gsd
        self.render = batch._Renderer(h, w, angles, opt, self.max_z, device)
        self.order = order
        self.anchor = start if scan_anchor else None
        self.opt = opt
        self.z = start.clone().requires_grad_()
        self.gray = color.clone().requires_grad_()
        self.vz = torch.zeros_like(start)
        self.vg = torch.zeros_like(color)
        self.gray_start = color
        # Unsupported side columns otherwise follow the colour smoothness
        # alone. Anchor their radiance to the sweep's sampled observations.
        self.outside = (~self.render.inside[0]).to(color.dtype)
        parts = [_guidance(im, angles, opt.noise_sd, balance) for im in images]
        self.target, self.info, weight, self.gains = (
            torch.tensor(np.stack(x), device=device, dtype=torch.float32) for x in zip(*parts))
        self.w = weight if adaptive else torch.ones_like(start)
        if order == 1 and matched_cutoff:
            self.w = self.w.sqrt()
        self.cy, y = _dct(h, device)
        self.cx, x = _dct(w, device)
        lap = y[:, None] + x
        sine = abs(math.sin(math.radians(angles[0])))
        # With reference precision k*0.25^4, both models have half gain
        # at rho=0.25^2 when w=1. This is independent of the input shape.
        self.reference = strength * sine * .25**4
        self.lam = strength * sine * (.25**2 if order == 1 else 1.)
        # Conservative scale for high-contrast scenes. Estimate each
        # scene separately so that a neighbour cannot change the step.
        power = [np.mean(gaussian_filter(data[0].mean(0), .7, order=(0, 1))**2)
                 for data in parts]
        scale = start.new_tensor(power)[:, None, None].mul_(2).clamp_min_(.0005)
        a = self.reference if scan_anchor else scale * sine**2
        self.inv_z = (a + self.lam * lap**order).reciprocal()
        self.gamma = .015
        self.inv_g = ((-.52*lap).exp() + self.gamma * lap + .05).reciprocal()

    def _solve(self, gradient, filt):
        # Cosine preconditioner only. The objective uses the actual free
        # stencils, so a ramp has no boundary penalty for order two.
        # A batched GEMM can choose a different reduction algorithm for
        # a remainder batch. Use the same two-axis reductions at every B.
        def axis(x, matrix):
            return (x[..., None, :] * matrix).sum(dim=-1)
        def apply(x, cy, cx):
            return axis(axis(x, cx).transpose(1, 2), cy).transpose(1, 2)
        return apply(apply(gradient, self.cy, self.cx) * filt, self.cy.T, self.cx.T)

    def _grad(self):
        z, gray = self.z, self.gray
        z.grad = gray.grad = None
        geom = z if self.anchor is None else z.detach()
        for out, src, crop in self.render.strips():
            predicted, _ = self.render(geom[:, src], gray[:, src])
            residual = predicted[:, :, crop] - self.target[:, :, out]
            penalty = .04**2 * ((1 + (residual / .04)**2).sqrt() - 1)
            (.5 * (penalty * self.render.inside).sum()).backward()
        loss = self.lam * _prior(z, self.w, self.order)
        if self.anchor is not None:
            loss = loss + .5 * self.reference * (z - self.anchor).square().sum()
        loss.backward()
        smooth = .5 * self.gamma * sum(gray.diff(dim=i).square().sum() for i in (1, 2))
        (smooth + .1 * (self.outside * (gray - self.gray_start).square()).sum()).backward()

    def step(self):
        self._grad()
        with torch.no_grad():
            # Heavy-ball momentum. Cap a single step to limit the local
            # linearization error during texture/geometry burn-in.
            self.vg.mul_(.35).add_(self._solve(self.gray.grad, self.inv_g), alpha=-.75)
            self.gray.add_(self.vg.clamp(-.05, .05)).clamp_(0., 1.)
            self.vz.mul_(.78).add_(self._solve(self.z.grad, self.inv_z), alpha=-.55)
            self.z.add_(self.vz.clamp(-.40, .40)).clamp_(-self.max_z, self.max_z)

    def run(self, steps):
        if self.z.is_cuda and steps >= 10:
            # Both warm-up updates execute. Capture records the next one,
            # which is executed exactly once per subsequent replay.
            stream = torch.cuda.Stream(device=self.z.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.step()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self.step()
                for _ in range(steps - 2):
                    graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
        else:
            for _ in range(steps):
                self.step()

    @torch.no_grad()
    def read(self, initial, gsd):
        z = self.z
        nadir = batch._Renderer(*z.shape[1:], [0.], self.opt, self.max_z, z.device)
        mean, opacity = nadir(z, z, camera=False)
        frozen, alpha0 = nadir(initial, initial, camera=False)
        fitted = torch.empty_like(self.target)
        for out, src, crop in self.render.strips():
            fitted[:, :, out] = self.render(z[:, src], self.gray[:, src])[0][:, :, crop]
        fields = dict(init_m=initial * gsd, init_mean_m=frozen[:, 0] * gsd,
                      init_opacity=alpha0[:, 0], centers_m=z * gsd,
                      mean_m=mean[:, 0] * gsd, opacity=opacity[:, 0],
                      fitted=fitted / self.gains[..., None, None],
                      information=self.info, weight=self.w)
        return {k: v.cpu().numpy() for k, v in fields.items()}

def fit_scene_batch(images, angles_deg, gsd_m, *, steps=100, seed=11, device="cuda",
                    max_batch=12, order=2, adaptive=True, balance=True, strength=.02,
                    matched_cutoff=False, scan_anchor=False,
                    detector_sigma_px=.65, noise_sd=.015, chunk_rows=32):
    """Fit independent symmetric pairs [B,2,H,W]. Return stacked NumPy arrays."""
    if isinstance(images, torch.Tensor):
        if images.device.type != "cpu":
            raise ValueError("provide CPU images to bound input memory")
        images = images.detach().numpy()
    data = np.asarray(images)
    angles = np.asarray(angles_deg, dtype=float)
    if (data.ndim != 4 or len(data) < 1 or data.shape[1] != 2 or min(data.shape[2:]) < 4
            or not np.issubdtype(data.dtype, np.floating) or not np.isfinite(data).all()):
        raise ValueError("expected finite floating [B,2,H,W], H,W>=4")
    if (angles.shape != (2,) or not 0 < abs(angles[0]) < 90 or angles[0] != -angles[1]):
        raise ValueError("need a symmetric signed camera pair")
    if (any(not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x)
            for x in (gsd_m, strength)) or gsd_m <= 0 or strength <= 0):
        raise ValueError("gsd_m and strength must be finite and positive")
    if (any(not isinstance(x, Integral) or isinstance(x, bool)
            for x in (steps, seed, max_batch, order)) or min(steps, seed) < 0
            or max_batch < 1 or order not in (1, 2)
            or not all(isinstance(x, bool) for x in (adaptive, balance, matched_cutoff, scan_anchor))):
        raise ValueError("invalid optimization settings")
    opt = ref._Options(detector_sigma_px=detector_sigma_px, noise_sd=noise_sd,
                       chunk_rows=chunk_rows)
    device = torch.device(device)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("use cpu or cuda")
    previous = torch.get_num_threads()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    pieces = []
    angles = angles.tolist()
    try:
        if previous > 3:
            torch.set_num_threads(3)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        with torch.enable_grad(), torch.autocast(device.type, enabled=False), \
                torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True,
                                            allow_tf32=False):
            i = 0
            while i < len(data):
                cap = max_batch
                if device.type == "cuda":
                    cap = min(cap, batch._limit(data.shape, angles, gsd_m, opt, device))
                chunk = data[i:i+cap].astype(float)
                z, gray, _ = batch._initialize(chunk, angles, gsd_m, [int(seed)]*len(chunk), opt)
                initial = z.to(device)
                descent = _Descent(chunk, angles, gsd_m, initial, gray.to(device), opt,
                                   order, strength, adaptive, balance, matched_cutoff, scan_anchor)
                descent.run(steps)
                pieces.append(descent.read(initial, gsd_m))
                del descent, initial
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                i += len(chunk)
        return {k: np.concatenate([x[k] for x in pieces]) for k in pieces[0]}
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        if previous > 3:
            torch.set_num_threads(previous)


def fit_scene(images, angles_deg, gsd_m, *, steps=100, seed=11, device="cpu", **options):
    """Single CPU or CUDA fit, [2,H,W], no simulation metadata."""
    if not isinstance(images, torch.Tensor):
        images = np.asarray(images)
    result = fit_scene_batch(images[None], angles_deg, gsd_m, steps=steps, seed=seed,
                             device=device, **options)
    return {k: v[0] for k, v in result.items()}
