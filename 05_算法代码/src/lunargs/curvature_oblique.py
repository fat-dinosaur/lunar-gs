"""Single-threaded orthographic stereo, in a common epipolar shear chart.

Grid lengths are in samples except for public metric heights. No simulator,
camera optimizer, reference elevation or target-specific prior is used.
"""
from dataclasses import dataclass
import math
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
import torch
import torch.nn.functional as F

from . import curvature as frozen
from . import pyramid as ref


def _pair(value, name, scalar=False):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"invalid {name}")
    if scalar and a.ndim == 0:
        a = np.repeat(a, 2)
    if a.shape != (2,):
        raise ValueError(f"need two {name}")
    return a.astype(float)


@dataclass
class _Geometry:
    """q = x - shear*z. Detector i sees c_i*q - b_i*z + offset_i."""
    c: np.ndarray
    s: np.ndarray
    b: np.ndarray
    shear: float
    tau: float
    leverage: float
    offset: np.ndarray
    sigma: np.ndarray
    zmax: float

    @classmethod
    def make(cls, angles, sigma, offset, zmax):
        c, s = np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))
        t = s / c
        tau = abs(t[1] - t[0]) / 2
        if tau < 1.e-7:
            raise ValueError("coincident or numerically degenerate rays")
        # The harmonic mean of the two opposite detector displacements.
        leverage = 2*tau*c.prod()/c.sum()
        return cls(c, s, c*(t-t.mean()), float(t.mean()), float(tau),
                   float(leverage), offset, sigma, zmax)


def _filters(g):
    # Equalize only the matching branch to the coarser ground PSF. The
    # native observation loss retains each camera's own detector response.
    effective = np.sqrt(g.sigma**2 + 1/12)
    sx = np.sqrt(np.maximum((g.c * (effective/g.c).max())**2 - effective**2, 0.))
    sy = np.sqrt(np.maximum(effective.max()**2 - effective**2, 0.))
    return np.stack((sy, sx), axis=1)


def _matrix(n, sd):
    if sd < 1.e-7:
        return np.eye(n)
    return gaussian_filter(np.eye(n), (sd, 0.), mode="reflect")


def _keys(u, width):
    """Cardinal four-tap cubic with finite, explicit support."""
    base = np.floor(u).astype(int)
    t = u - base
    j = base[..., None] + np.arange(-1, 3)
    k = np.stack((-.5*t*(1-t)**2, 1-2.5*t**2+1.5*t**3,
                  .5*t+2*t**2-1.5*t**3, -.5*t**2*(1-t)), axis=-1)
    return j.clip(0, width-1), k


class _Stereo:
    def __init__(self, images, g, noise, balance):
        _, h, w = images.shape
        self.g, self.noise = g, noise
        self.x = np.arange(w) - (w-1)/2
        self.u = g.c[:, None]*self.x + g.offset[:, None] + (w-1)/2
        self.support = np.ones(w, bool)
        self.frames, self.blurs, self.noise_y, self.operators = [], [], [], []
        for i, (sy, sx) in enumerate(_filters(g)):
            margin = 2 + round(4*sx) + abs(g.b[i])*g.zmax
            self.support &= (self.u[i] >= margin) & (self.u[i] <= w-1-margin)
            mx, my = _matrix(w, sx), _matrix(h, sy)
            self.frames.append(my @ images[i] @ mx.T)
            self.blurs.append(mx)
            self.noise_y.append(np.sum(my**2, axis=1))
            j, k = _keys(self.u[i], w)
            self.operators.append((mx[j]*k[..., None]).sum(1))
        if self.support.sum() < 5:
            raise ValueError("no common plane-sweep interval for this tile and search range")
        self.frames = np.stack(self.frames)
        zero = np.stack([self.sample(i, np.array([0.]))[0][0] for i in range(2)])
        med = np.maximum(np.median(zero[:, :, self.support], axis=(1, 2)), .01)
        self.gains = np.sqrt(med.prod())/med if balance else np.ones(2)
        self.frames *= self.gains[:, None, None]
        self.average = (zero*self.gains[:, None, None]).mean(0)

    def sample(self, i, z):
        """[plane,H,W] samples and variance gain, including interpolation phase."""
        u = self.u[i] - self.g.b[i]*z[:, None]
        j, k = _keys(u, len(self.x))
        value = (self.frames[i].T[j]*k[..., None]).sum(axis=2).transpose(0, 2, 1)
        taps = (self.blurs[i][j]*k[..., None]).sum(axis=2)
        gain = (taps**2).sum(-1)[:, None, :]*self.noise_y[i][None, :, None]
        return value, gain

    def sweep(self, steps):
        # Streaming soft posterior with a running per-pixel log-sum-exp.
        # All hypotheses at a pixel use the same finite-support data.
        planes = np.linspace(-self.g.zmax, self.g.zmax, 2*steps+1)
        window = (1, 5, 5)
        use = self.support[None, None, :].astype(float)
        denom = uniform_filter(use, window).clip(min=1.e-6)
        variance = self.noise**2*self.gains**2
        temp = max(variance.mean(), 1.e-7)*8/25
        top = -np.inf
        total, weighted = 0., 0.
        for start in range(0, len(planes), 8):
            part = planes[start:start+8]
            a, da = self.sample(0, part)
            b, db = self.sample(1, part)
            cost = .5*((a-b)**2 - da*variance[0] - db*variance[1])
            logits = -uniform_filter(cost*use, window)/denom/temp
            peak = np.maximum(top, logits.max(0))
            old = np.exp(top-peak)
            mass = np.exp(logits-peak)
            weighted = old*weighted + (mass*part[:, None, None]).sum(0)
            total = old*total + mass.sum(0)
            top = peak
        z = weighted / total
        # Extrapolation supplies latent boundary values only. It never
        # turns those columns into supported measurements.
        j = np.flatnonzero(self.support)
        z = gaussian_filter(z[:, j], .9)
        z = np.pad(z, ((0, 0), (j[0], len(self.x)-1-j[-1])), mode="edge")
        gray = []
        for i in range(2):
            u = self.u[i] - self.g.b[i]*z
            col, k = _keys(u, len(self.x))
            gray.append((self.frames[i][np.arange(len(z))[:, None, None], col]*k).sum(-1))
        return z, np.mean(gray, 0)

    def guidance(self):
        # Horizontal derivative in q, not in either native camera. Remove
        # noise after the actual horizontal resampling and vertical blur.
        h, w = self.average.shape
        derivative = gaussian_filter(np.eye(w), (2., 0.), order=(1, 0))
        vertical = _matrix(h, 2.)
        slope = vertical @ self.average @ derivative.T
        floor = np.zeros_like(slope)
        for i, (sy, _) in enumerate(_filters(self.g)):
            vy = np.sum((vertical @ _matrix(h, sy))**2, axis=1)
            vx = np.sum((derivative @ self.operators[i])**2, axis=1)
            floor += (.5*self.noise*self.gains[i])**2 * np.outer(vy, vx)
        energy = gaussian_filter((slope**2 - floor)*self.support, 4.)
        norm = gaussian_filter(self.support.astype(float), 4.)
        energy = np.maximum(energy / norm.clip(min=1.e-8), 0.)
        noise = max(self.noise**2, 1.e-8) * np.sum(self.gains**2)
        info = energy*(2*self.g.tau)**2/noise
        info[:, ~self.support] = 0.
        rel = info / max(np.median(info[:, self.support]), 1.e-6)
        weight = .003 + .997/(1+(rel/2)**6)
        fine = gaussian_filter(self.average, .7, order=(0, 1))
        return info, weight, max(.0005, 2*np.mean(fine[:, self.support]**2))

class _Camera(ref._Splat):
    """Native detector PSFs after occlusion, never a deconvolved observation."""
    def __init__(self, h, w, g, opt):
        super().__init__(h, w, [0., 0.], opt)
        vector = lambda a: torch.tensor(a, dtype=torch.float32)[:, None, None]
        self.c, self.s = vector(g.c), vector(g.b)
        self.x = self.x + vector(g.offset/g.c)
        # Projected disc plus the lost fraction of a box aperture's
        # variance. Keep the original vertical disc; avoid zero-width
        # horizontal footprints at strong foreshortening.
        sig = np.sqrt(opt.sigma_xy_px**2 + (1/g.c**2-1)/12)
        self.opt = SimpleNamespace(**(vars(opt) | {"sigma_xy_px": vector(sig)[..., None]}))
        radius = math.ceil(3*g.sigma.max())
        taps = []
        for sd in g.sigma:
            size = math.ceil(3*sd)
            native = ref._kernel(sd, size) if sd else torch.ones(1)
            vec = F.pad(native, (radius-size,)*2)
            taps.append(torch.outer(vec, vec))
        self.psf = torch.stack(taps)[:, None]
        self.radius = radius

    def __call__(self, z, gray):
        image, opacity = super().__call__(z, gray, camera=False)
        r = self.radius
        if r:
            image = F.conv2d(F.pad(image[None], (r,)*4, mode="replicate"),
                             self.psf, groups=2)[0]
        return image, opacity


def _bounds(h, w, g):
    # At every z in the search interval the entire blur + splat stencil
    # must fit inside the projected chart and the detector tile.
    cx = (w-1)/2
    r = np.ceil(3*g.sigma) + 2.
    span = cx*g.c - np.abs(g.b)*g.zmax - r
    left = np.maximum(-cx+r, g.offset-span)
    right = np.minimum(cx-r, g.offset+span)
    x = np.arange(w) - cx
    y = np.arange(h)
    okx = (x >= left[:, None]) & (x <= right[:, None])
    oky = (y >= r[:, None]) & (y <= h-1-r[:, None])
    support = oky[:, :, None] & okx[:, None, :]
    if np.any(np.sum(okx, axis=1) < 3) or np.any(np.sum(oky, axis=1) < 3):
        raise ValueError("insufficient native support; use a larger tile or a tighter depth bound")
    return left, right, r, support


def _map_support(z, g, bounds, *, entire=False):
    # z is sampled on the physical map, not on the sheared chart.
    h, w = z.shape
    left, right, r, _ = bounds
    x = np.arange(w) - (w-1)/2
    y = np.arange(h)[:, None]
    use = np.ones_like(z, dtype=bool)
    for depth in ((-g.zmax, g.zmax) if entire else (z,)):
        q = x - g.shear*depth
        use &= np.abs(q) <= (w-1)/2-2
        for i in range(2):
            u = g.c[i]*x - g.s[i]*depth + g.offset[i]
            use &= (u >= left[i]) & (u <= right[i])
            use &= (y >= r[i]) & (y <= h-1-r[i])
    return use


def _physical_centers(z, shear):
    # Invert x(q) piecewise linearly. Multiple hits or reversed cells are
    # not a single-valued DEM. Flag holes rather than extrapolating.
    if shear == 0:
        return z.copy()
    x = np.arange(z.shape[1])
    out = np.full_like(z, np.nan)
    for i, line in enumerate(z):
        u = x + shear*line
        if np.all(np.diff(u) > 0):
            out[i] = np.interp(x, u, line, left=np.nan, right=np.nan)
            continue
        # Half-open intervals avoid counting a vertex twice.
        left, right = u[:-1, None], u[1:, None]
        hit = (left <= x) & (x < right)
        reverse = (right <= x) & (x < left)
        valid = (hit.sum(0) == 1) & ~reverse.any(0)
        idx = hit.argmax(0)[valid]
        t = (x[valid] - u[idx]) / (u[idx+1] - u[idx])
        out[i, valid] = line[idx]*(1-t) + line[idx+1]*t
    return out


def _native(images, g, gsd, intervals, steps, seed, opt, strength, balance, bounds):
    _, h, w = images.shape
    stereo = _Stereo(images, g, opt.noise_sd, balance)
    init, gray = stereo.sweep(intervals)
    info, weight, scale = stereo.guidance()
    camera = _Camera(h, w, g, opt)
    target = torch.tensor(images*stereo.gains[:, None, None], dtype=torch.float32)
    use = torch.from_numpy(bounds[3].copy())
    outside = torch.tensor(~stereo.support)
    initial = torch.tensor(init, dtype=torch.float32)
    gray0 = torch.tensor(gray, dtype=torch.float32)
    gray0 += .0001*torch.randn((h, w), generator=torch.Generator().manual_seed(seed))
    gray0.clamp_(0, 1)
    z = initial.clone().requires_grad_()
    color = gray0.clone().requires_grad_()
    vz, vc = torch.zeros_like(z), torch.zeros_like(color)
    weights = torch.tensor(weight, dtype=torch.float32)[None]
    cy, ly = frozen._dct(h, "cpu")
    cx, lx = frozen._dct(w, "cpu")
    lap = ly[:, None] + lx
    lam = strength*g.leverage
    gamma = .015
    # q-gradient scales with half the difference of the tangents.
    # The curvature coefficient uses the harmonic detector displacement.
    # Bound the preconditioner, not the photometric leverage. Near-parallel
    # rays cannot justify an arbitrarily large update along an affine mode.
    inv_z = (scale*max(g.tau, .20)**2 + lam*lap.square()).reciprocal()
    inv_c = ((-.52*lap).exp() + gamma*lap + .05).reciprocal()

    def solve(grad, filt):
        return cy.T @ ((cy @ grad @ cx.T)*filt) @ cx

    for _ in range(steps):
        z.grad = color.grad = None
        for out, src, crop in camera.strips():
            rendered, _ = camera(z[src], color[src])
            r = rendered[:, crop] - target[:, out]
            loss = .04**2 * ((1 + (r/.04).square()).sqrt()-1)
            (.5*(loss*use[:, out]).sum()).backward()
        (lam*frozen._prior(z[None], weights, 2)).backward()
        reg = .5*gamma*sum(color.diff(dim=i).square().sum() for i in (0, 1))
        (reg + .1*(outside*(color-gray0).square()).sum()).backward()
        with torch.no_grad():
            vc.mul_(.35).add_(solve(color.grad, inv_c), alpha=-.75)
            color.add_(vc.clamp(-.05, .05)).clamp_(0., 1.)
            vz.mul_(.78).add_(solve(z.grad, inv_z), alpha=-.55)
            z.add_(vz.clamp(-.4, .4)).clamp_(-g.zmax, g.zmax)

    with torch.no_grad():
        nadir = ref._Splat(h, w, [0.], opt)
        nadir.s.fill_(-g.shear)
        mean, opacity = nadir(z, z, camera=False)
        frozen_z, init_alpha = nadir(initial, initial, camera=False)
        fitted = torch.empty_like(target)
        for out, src, crop in camera.strips():
            fitted[:, out] = camera(z[src], color[src])[0][:, crop]
        return dict(mean_m=mean[0].numpy()*gsd, opacity=opacity[0].numpy(),
                    init_mean_m=frozen_z[0].numpy()*gsd, init_opacity=init_alpha[0].numpy(),
                    centers_m=_physical_centers(z.numpy(), g.shear)*gsd,
                    init_m=_physical_centers(initial.numpy(), g.shear)*gsd,
                    fitted=fitted.numpy()/stereo.gains.astype("f4")[:, None, None],
                    gains=stereo.gains, information=info, weight=weight,
                    chart_centers_m=z.numpy()*gsd, chart_init_m=init*gsd,
                    sweep_columns=stereo.support.copy())

def fit_scene(images, angles_deg, gsd_m, *, max_abs_m=3., increment_m=None,
              origin_m=0., offsets_px=(0., 0.), detector_sigma_px=.65, noise_sd=.015,
              steps=100, seed=11, device="cpu", chunk_rows=32, balance=True,
              strength=.02, mode="auto"):
    """Fit co-centred, row-rectified local orthographic views on CPU.

    images: floating [2,H,W] with no missing values, same pitch as the map.
    For x in grid spacings and height H in metres, the column in camera i
    is cx + offsets_px[i] + x*cos(a_i) - (H-origin_m)*sin(a_i)/gsd_m.
    The search is centred on origin_m; offsets use the same reference.
    Use height_m (masked) for analysis. mean_m is the raw nadir readout.
    'auto' retains the frozen symmetric path for its original settings;
    'native' always uses the shear chart. 'compat' requires the old case.
    """
    if str(device) != "cpu":
        raise ValueError("this implementation is CPU only")
    if isinstance(images, torch.Tensor):
        if images.device.type != "cpu":
            raise ValueError("CPU input required")
        images = images.detach().numpy()
    data = np.asarray(images)
    if (np.ma.isMaskedArray(images) or data.ndim != 3 or data.shape[0] != 2
            or min(data.shape[1:]) < 9 or data.dtype.kind != "f" or not np.isfinite(data).all()):
        raise ValueError("need two finite grayscale frames on the same row grid")
    angles = _pair(angles_deg, "angles")
    sigma = _pair(detector_sigma_px, "detector sigmas", scalar=True)
    offset = _pair(offsets_px, "column offsets")
    if (np.max(np.abs(angles)) >= 90 or np.any(sigma < 0)
            or mode not in ("auto", "native", "compat")):
        raise ValueError("invalid angles, detector sigmas or mode")
    if (any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
            for v in (origin_m, gsd_m, max_abs_m, strength))
            or min(gsd_m, max_abs_m, strength) <= 0):
        raise ValueError("invalid metric parameters")
    if (not isinstance(balance, bool) or any(not isinstance(v, Integral) or isinstance(v, bool)
            for v in (steps, seed, chunk_rows)) or min(seed, steps) < 0):
        raise ValueError("invalid seed, step count or switch")
    compat = (angles[0] == -angles[1] and max_abs_m == 3 and sigma[0] == sigma[1]
              and not offset.any() and (increment_m is None or increment_m == .1))
    if mode == "compat" and not compat:
        raise ValueError("compat requires the original symmetric geometry and search")
    use_old = mode != "native" and compat
    if increment_m is None:
        increment_m = .1 if use_old else .2*gsd_m
    opt = ref._Options(max_abs_m=max_abs_m, increment_m=increment_m,
                       detector_sigma_px=0., noise_sd=noise_sd, chunk_rows=chunk_rows)
    g = _Geometry.make(angles, sigma, offset, max_abs_m/gsd_m)
    h, w = data.shape[1:]
    bounds = _bounds(h, w, g)
    if max_abs_m/increment_m > 8192 or not math.isfinite(g.zmax):
        raise ValueError("requested search exceeds the CPU tile budget")
    intervals = math.ceil(max_abs_m/increment_m)
    # Reject pathological requests before allocating a volume. The legacy
    # renderer pads the full layer extent and has a larger scatter buffer.
    rows = min(h, chunk_rows + 2*(2 + math.ceil(3*sigma.max())))
    bins = 2*math.ceil(g.zmax + .5) + 2
    cells = w * h * bins
    if use_old:
        cells = max(cells*32, w*rows*bins*2*32, h*w*(2*intervals+1))
    if max(w, h) > 512 or cells > 24_000_000:
        raise ValueError("requested extent exceeds the CPU tile budget")
    previous = torch.get_num_threads()
    try:
        if previous != 1:
            torch.set_num_threads(1)
        with torch.enable_grad(), torch.autocast("cpu", enabled=False):
            if use_old:
                result = frozen.fit_scene(data, angles, gsd_m, device="cpu", seed=seed,
                                          steps=steps, strength=strength, balance=balance,
                                          chunk_rows=chunk_rows, detector_sigma_px=sigma[0],
                                          noise_sd=noise_sd)
                gains = frozen._guidance(data.astype(float), angles, noise_sd, balance)[3]
                result.update(gains=gains, chart_centers_m=result["centers_m"].copy(),
                              chart_init_m=result["init_m"].copy(), sweep_columns=np.ones(w, bool))
            else:
                result = _native(data.astype(float), g, gsd_m, intervals, steps,
                                 int(seed), opt, strength, balance, bounds)
    finally:
        if previous != 1:
            torch.set_num_threads(previous)
    z = result["mean_m"].astype(float)/gsd_m
    full = _map_support(z, g, bounds, entire=True)
    observed = _map_support(z, g, bounds)
    cols = np.flatnonzero(result["sweep_columns"])
    q = np.arange(w) - g.shear*z
    full &= ((np.arange(w)-abs(g.shear)*g.zmax >= cols[0]) &
             (np.arange(w)+abs(g.shear)*g.zmax <= cols[-1]))
    observed &= (q >= cols[0]) & (q <= cols[-1])
    sat = np.abs(result["centers_m"]) >= max_abs_m*(1 - .5/intervals)
    valid = observed & (result["opacity"] >= .5) & np.isfinite(result["centers_m"]) & ~sat
    # An exactly blank horizontal epipolar signal is unobservable. For
    # real weak texture, keep geometric coverage separate from precision.
    informative = all(np.any(frame[:, 1:] != frame[:, :-1]) for frame in data)
    if not informative:
        valid[:] = False
    if origin_m != 0:
        for name in ("init_m", "init_mean_m", "centers_m", "mean_m",
                     "chart_init_m", "chart_centers_m"):
            result[name] = result[name].astype(float) + origin_m
    result.update(height_m=np.where(valid, result["mean_m"], np.nan), valid=valid,
                  support=observed, all_depth_support=full, saturated=sat,
                  valid_all_depth=valid & full, has_horizontal_texture=informative,
                  detector_support=bounds[3], backend="compat" if use_old else "native",
                  shear=g.shear, half_tangent_gap=g.tau, leverage=g.leverage,
                  disparity_px_per_m=2*g.tau/gsd_m, increment_m=max_abs_m/intervals,
                  detector_shift_px_per_m=np.abs(g.b)/gsd_m)
    return result
