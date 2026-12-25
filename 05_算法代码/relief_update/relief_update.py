"""CPU relief refinement from two ortho views in one local reference plane.

Arrays use (row, column). Vectors use (east, south) in that order.
Pixel i observes (col,row) + slopes[i] * residual_m / gsd_m.
Pure NumPy/PyTorch. No reads, reference surfaces, scene IDs or GPU calls.
"""
import math
from numbers import Integral, Real

import numpy as np
import torch
import torch.nn.functional as F


def _array(a, what):
    if isinstance(a, torch.Tensor):
        if a.device.type != "cpu":
            raise ValueError("provide CPU inputs")
        a = a.detach().numpy()
    b = np.asarray(a)
    if np.ma.isMaskedArray(a) or b.dtype.kind not in "iuf" or np.isinf(b).any():
        raise ValueError(f"{what}: use real arrays and NaN for missing values")
    return np.ascontiguousarray(b, dtype=np.float64)


def _stencil(size):
    y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    return torch.stack((x, y), -1).float().reshape(1, -1, 2)


def _solve_axis(n):
    k = torch.arange(n, dtype=torch.float64)
    c = (math.pi / n*k[:, None]*(k[None]+.5)).cos()*math.sqrt(2/n)
    c[0] /= math.sqrt(2.)
    rho = 2-2*(math.pi/n*k).cos()
    return c.float(), (rho[:, None]+rho).float()


def _bend(z, keep):
    """Half squared Frobenius Hessian, using only complete stencils."""
    dx, dy = z.diff(dim=1), z.diff(dim=0)
    x = keep[:, :-1] & keep[:, 1:]
    y = keep[:-1, :] & keep[1:, :]
    return .5*((dx.diff(dim=1).square()*(x[:, 1:] & x[:, :-1])).sum() +
               (dy.diff(dim=0).square()*(y[1:, :] & y[:-1, :])).sum() +
               2*(dx.diff(dim=0).square()*(x[1:, :] & x[:-1, :])).sum())


class _Splat:
    """4x4 compact Gaussian footprints and ordered optical-depth layers."""
    def __init__(self, slopes, sources, sigma):
        self.n = len(sources)
        self.grid = _stencil(self.n)
        self.slope = slopes.reshape(2, -1, 2)
        self.source = sources.flatten()
        self.sigma = sigma
        self.taps = torch.arange(-1, 3)

    def project(self, z):
        return self.grid + self.slope*z.reshape(1, -1, 1)

    def footprint(self, z):
        uv = self.project(z)
        ij = uv.floor().long()[..., None] + self.taps
        d = (ij - uv[..., None]).abs()
        # C1 window at the compact-support edge. Normalize before clipping
        # to the detector: mass falling outside the tile is lost.
        edge = ((2-d)*2).clamp(0., 1.)
        k = torch.exp(-.5*(d/self.sigma).square()) * (edge.square()*(3-2*edge))
        k = k / k.sum(-1, keepdim=True)
        k = k * ((ij >= 0) & (ij < self.n))
        x, y = ij.clamp(0, self.n-1).unbind(2)
        wx, wy = k.unbind(2)
        pix = (x[..., None, :]+self.n*y[..., :, None]).flatten(2)
        mass = (wx[..., None, :]*wy[..., :, None]).flatten(2)
        return pix, mass*self.source[None, :, None]

    def render(self, z, color, observed=None):
        """Normalized radiance, opacity, mass, optional per-source diagnostics."""
        n2 = z.numel()
        pix, k = self.footprint(z)
        # As in pyramid._Splat, deposit into two neighbouring layers.
        # Along each orthographic ray larger height is nearer the camera.
        depth = -.5*z.flatten() + .5
        near = depth.floor().long()
        frac = (depth-near)[None, :, None]
        near -= near.min()
        count = int(near.max())+2
        idx = pix + n2*near[None, :, None]
        idx = torch.cat((idx, idx+n2), dim=2).flatten(1)
        mass = torch.cat((k*(1-frac), k*frac), 2)

        def scatter(v):
            bins = z.new_zeros((2, count*n2))
            return bins.scatter_add_(1, idx, v.flatten(1)).view(2, count, n2)

        # Unit optical depth per point, with no tunable opacity per pixel.
        tau = scatter(mass)
        energy = scatter(mass*color.reshape(1, n2, 1))
        accum = tau.cumsum(dim=1)
        trans = (tau-accum).exp()
        factor = trans*torch.where(tau < 1.e-4, 1-.5*tau,
                                   -torch.expm1(-tau)/tau.clamp_min(1.e-4))
        opacity = -torch.expm1(-accum[:, -1])
        image = (energy*factor).sum(dim=1)/opacity.clamp_min(1.e-7)
        shape = (2, self.n, self.n)
        result = (image.view(shape), opacity.view(shape), accum[:, -1].view(shape))
        if observed is None:
            return result
        # Source mass landing on valid observations, before and after
        # per-ray attenuation. The latter is not a probability of accuracy.
        detector = observed.flatten(1).float()
        seen = detector.gather(1, pix.flatten(1)).view_as(k)
        cover = (k*seen).sum(-1)
        visible = (factor*detector[:, None]).flatten(1).gather(1, idx)
        visible = (mass.flatten(1)*visible).reshape_as(mass).sum(-1)
        return result + (cover.view(shape).clamp(0., 1.), visible.view(shape))


def _sample(images, observed, coords):
    # Gather at the initial height to estimate global exposure and start
    # the shared radiance only. Training is forward rendering.
    n = images.shape[-1]
    grid = (coords*2/(n-1)-1).view(2, n, n, 2)
    pair = torch.stack((images, observed.float()), dim=1)
    sampled = F.grid_sample(pair, grid, mode="bilinear", align_corners=True)
    return sampled[:, 0]/sampled[:, 1].clamp_min(1.e-6), sampled[:, 1]


def _exposure(sampled, shared, affine):
    """Robust affine matching by shared-support marginal quantiles.

    fit_norm = gain * original + bias. A common gauge scales texture
    contrast to about 0.1 without making the two views independently fit
    the geometry. With affine=False only a single shared scale is used.
    """
    values = sampled[:, shared].double().numpy()
    if not values.size:
        return torch.ones(2, 1, 1), torch.zeros(2, 1, 1), False
    lo, center, hi = np.quantile(values, [.1, .5, .9], axis=1)
    span = hi-lo
    if not affine:
        span = np.repeat(np.mean(span), 2)
        center = np.repeat(np.mean(center), 2)
    if np.any((hi-lo) <= 1.e-6*np.maximum(np.abs(center), 1.e-4)):
        return torch.ones(2, 1, 1), torch.zeros(2, 1, 1), False
    gain = .25/span
    return (torch.tensor(gain, dtype=torch.float32)[:, None, None],
            torch.tensor(.5-center*gain, dtype=torch.float32)[:, None, None], True)


def _fit(data, init, slopes, pitch, steps, anchor, curvature, affine, photo,
         max_abs_m, max_update_m, sigma_px):
    n = len(init)
    have = torch.from_numpy(np.isfinite(init))
    observed = torch.from_numpy(np.isfinite(data))
    z0 = torch.tensor(np.nan_to_num(init)/pitch, dtype=torch.float32)
    images = torch.tensor(np.nan_to_num(data), dtype=torch.float32)
    slope = torch.tensor(slopes, dtype=torch.float32)
    model = _Splat(slope, have, sigma_px)
    uv = model.project(z0)
    sampled, ok = _sample(images, observed, uv)
    support = have & (ok.amin(0) > .999)
    gain, bias, textured = _exposure(sampled, support, affine)
    target = (images*gain+bias)*observed
    color0 = ((sampled*gain+bias)*ok).sum(0)/ok.sum(0).clamp_min(1.e-6)
    color0[ok.sum(0) == 0] = .5
    color0.clamp_(-.5, 1.5)
    distance = torch.minimum(uv, n-1-uv)
    motion = model.slope.abs()*(max_update_m/pitch)
    safe = (distance >= 1+motion).all(-1).all(0).view(n, n)
    leverage = .5*torch.linalg.vector_norm(slope[1]-slope[0], dim=-1)
    with torch.no_grad():
        _, opacity0, _, cov0, vis0 = model.render(z0, color0, observed)
        # Fixed weights avoid creating holes just to suppress loss.
        rays = (opacity0/.6).clamp(max=1.) * observed
        active = (support & safe & (cov0.amin(0) >= .9) & (vis0.amin(0) >= .18)
                  & (leverage > 1.e-5) & textured)
    z = z0.clone().requires_grad_()
    gray = color0.clone().requires_grad_()
    if steps and active.any():
        q, lap = _solve_axis(n)
        # Spectral preconditioning changes step sizes only. Curvature
        # itself uses the free boundary and masks holes in the initial DEM.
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
            loss = anchor*.5*(z-z0).square().sum() + curvature*_bend(z, have)
            if photo:
                prediction = model.render(z, gray)[0]
                diff = prediction-target
                cost = .045**2*((1 + (diff/.045).square()).sqrt()-1)
                loss = loss + .5*(rays*cost).sum()
                loss = loss + .5*gamma*sum(gray.diff(dim=d).square().sum() for d in (0, 1))
            loss.backward()
            with torch.no_grad():
                if photo:
                    vg.mul_(.30).add_(solve(gray.grad, inv_gray), alpha=-.68)
                    gray.add_(vg.clamp(-.12, .12)).clamp_(-.5, 1.5)
                vz.mul_(.62).add_(solve(z.grad*active, inv_z), alpha=-.42)
                shift = (z-z0+vz.clamp(-.30, .30)).clamp(-max_update_m/pitch, max_update_m/pitch)
                z.copy_((z0+shift*active).clamp(-max_abs_m/pitch, max_abs_m/pitch))
    with torch.no_grad():
        fitted, opacity, weight, cover, visible = model.render(z, gray, observed)
        fitted = ((fitted-bias)/gain).masked_fill(opacity < 1.e-6, torch.nan)
        delta = (z-z0).numpy().astype(float)*pitch
        delta[~active.numpy()] = 0.
        residual = (init+delta).clip(-max_abs_m, max_abs_m)
        if not np.isfinite(residual[have.numpy()]).all():
            raise FloatingPointError("nonfinite height after optimization")
        valid = active.numpy()
        usable = valid & (cover.amin(0).numpy() >= .9) & (visible.amin(0).numpy() >= .18)
        return dict(residual_m=residual, init_m=init.copy(), delta_m=residual-init,
                    valid=valid, usable=usable, coverage=cover.amin(0).numpy(),
                    coverage_views=cover.numpy(), visibility=visible.numpy(),
                    opacity=opacity.numpy(), image_weight=weight.numpy(), fitted=fitted.numpy(),
                    gain=gain.flatten().numpy(), bias=bias.flatten().numpy())


def refine(images, residual_init_m, slopes, gsd_m=2.0, *, steps=40, device="cpu",
           anchor=.00020, curvature=.00065, affine=True, photo=True,
           max_abs_m=60., max_update_m=2.5, sigma_px=.60):
    """Refine residual heights on a fixed square east/south grid.

    images [2,N,N], residual_init_m [N,N], slopes [2,2] or [2,N,N,2]
    (column,row offsets in m per metre of positive height). No z0 needed.
    NaN is missing. valid denotes the fixed initially eligible support.
    Ineligible cells retain the input. steps=0 preserves the entire DEM.
    Returned NumPy arrays are independent of the caller's buffers.
    """
    if str(device) != "cpu":
        raise ValueError("single-threaded CPU only")
    if (isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0
            or not all(isinstance(v, bool) for v in (affine, photo))):
        raise ValueError("nonnegative integer steps and Boolean switches required")
    if (any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
            for v in (gsd_m, anchor, curvature, max_abs_m, max_update_m, sigma_px))
            or min(gsd_m, max_abs_m) <= 0 or min(anchor, curvature, max_update_m) < 0
            or not .35 <= sigma_px <= .85):
        raise ValueError("invalid metric, prior or kernel settings")
    init = _array(residual_init_m, "residual_init_m")
    data = _array(images, "images")
    slope = _array(slopes, "slopes")
    if (init.ndim != 2 or init.shape[0] != init.shape[1] or not 8 <= len(init) <= 256
            or data.shape != (2, *init.shape) or slope.shape not in ((2, 2), (2, *init.shape, 2))
            or not np.isfinite(slope).all() or np.any(np.abs(init) > max_abs_m)):
        raise ValueError("check square tile, input shape, finite slopes and initial height range")
    if (max_abs_m/gsd_m+4)*init.size > 2_500_000:
        raise ValueError("depth layer budget exceeded")
    old = torch.get_num_threads()
    try:
        if old != 1:
            torch.set_num_threads(1)
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast("cpu", enabled=False):
            return _fit(data, init, slope, gsd_m, int(steps), anchor, curvature, affine,
                        photo, max_abs_m, max_update_m, sigma_px)
    finally:
        if old != 1:
            torch.set_num_threads(old)
