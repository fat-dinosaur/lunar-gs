"""Batched CUDA implementation of the frozen pyramid solver.

Fit arrays of shape [scene,view,height,width] with a shared camera group.
The CPU entry delegates to the scalar reference. No model/data cache.
"""

import math
from numbers import Integral, Real
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

from . import pyramid as ref


def _slot_count(w, angles, maximum):
    # Projected columns of sources K apart differ by at least
    # K*cos(a) - 2*maximum*abs(sin(a)). If this exceeds five pixels,
    # their footprints cannot overlap. Distinct slots remove atomics.
    reach = max((5 + 2 * maximum * abs(math.sin(math.radians(a)))) /
                math.cos(math.radians(a)) for a in angles)
    return min(w, math.ceil(reach + 1e-4))


class _Vertical(torch.autograd.Function):
    """Symmetric five-tap zero-padded convolution is its own adjoint."""

    @staticmethod
    def forward(ctx, data, taps):
        ctx.save_for_backward(taps)
        x = F.pad(data, (0, 0, 2, 2))
        return (taps[2] * x[..., 2:-2, :] +
                taps[1] * (x[..., 1:-3, :] + x[..., 3:-1, :]) +
                taps[0] * (x[..., :-4, :] + x[..., 4:, :]))

    @staticmethod
    def backward(ctx, grad):
        return _Vertical.apply(grad, *ctx.saved_tensors), None


def _pad(x, p):
    # Same boundary as "replicate" without atomic sums in its backward pass.
    x = torch.cat((x[..., :1].expand(*x.shape[:-1], p), x,
                   x[..., -1:].expand(*x.shape[:-1], p)), -1)
    return torch.cat((x[..., :1, :].expand(-1, -1, p, -1), x,
                      x[..., -1:, :].expand(-1, -1, p, -1)), -2)


class _Renderer(ref._Splat):
    """Batched deposit followed by the reference layer compositor."""

    def __init__(self, h, w, angles, opt, maximum, device):
        super().__init__(h, w, angles, opt)
        # Build trigonometry, support mask and both filters in reference precision.
        bound = (w - 1) / 2 * self.c - maximum * self.s.abs() - 2
        inside = self.x.abs() <= bound.clamp_min(0.5)
        self.count = h * int(inside.sum())
        self.inside = inside.to(device)
        for name in ("c", "s", "x", "row", "offset", "vertical", "psf"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value.to(device))
        self.slots = _slot_count(w, angles, maximum)
        self.slot = (torch.arange(w, device=device) % self.slots).view(1, 1, 1, w, 1)
        # Pad only the far end. Each member retains its own additive top
        # offset and fractional weights, without per-step GPU-to-CPU sync.
        self.layers = 2 * math.ceil(maximum / opt.layer_px + 0.5) + 2

    def _mass(self, z, value):
        b, h, w = z.shape
        center = self.x * self.c - z[:, None] * self.s + (w - 1) / 2
        col = center.round().long()[..., None] + self.offset
        dx = (col - center[..., None]) / (self.opt.sigma_xy_px * self.c[..., None])
        kernel = torch.exp(-0.5 * dx.square()) * ((col >= 0) & (col < w))
        pix = col.clamp(0, w - 1) + self.row[:, :h]
        scaled = z / self.opt.layer_px
        # Match the reference's Python float ceil (including half-ULP ties).
        maximum = scaled.detach().amax(dim=(1, 2), keepdim=True)
        top = (maximum.double() + 0.5).ceil().to(scaled.dtype)
        layer = top - scaled - 0.5
        near = layer.floor().long()
        fraction = (layer - near)[:, None, ..., None]
        idx = pix + (h * w) * near[:, None, ..., None]
        stride = self.layers * h * w * self.slots
        valid = (col >= 0) & (col < w)
        # Invalid projections deposit exact zeros to one discarded bin.
        idx = idx * self.slots + self.slot
        idx = torch.cat((idx.masked_fill(~valid, stride),
                         (idx + h * w * self.slots).masked_fill(~valid, stride)), dim=-1)
        idx = idx.reshape(b * len(self.c), -1)
        strength = torch.cat((kernel * (1 - fraction), kernel * fraction), dim=-1)

        def deposit(data):
            bins = data.new_zeros(b * len(self.c), stride + 1)
            bins.scatter_(1, idx, data.reshape_as(idx))
            return bins[:, :-1].view(-1, self.layers, h, w, self.slots).sum(-1)

        tau = deposit(strength)
        energy = deposit(strength * value[:, None, ..., None])
        volume = torch.stack((tau, energy))
        blurred = _Vertical.apply(volume, self.vertical.flatten())
        return (blurred.view_as(volume) * self.opt.optical_thickness).unbind()

    def __call__(self, z, value, *, camera=True):
        image, opacity = super().__call__(z, value, camera=False)
        if camera and self.psf is not None:
            image = F.conv2d(_pad(image[:, None], self.psf.shape[-1] // 2), self.psf)[:, 0]
        shape = (len(z), len(self.c), *z.shape[-2:])
        return image.view(shape), opacity.view(shape)


def _axis_map(source, target, device):
    # Weights of the frozen bicubic resize, including border treatment.
    basis = torch.eye(source, dtype=torch.float32)[:, None, None, :]
    return F.interpolate(basis, (1, target), mode="bicubic",
                         align_corners=False)[:, 0, 0].to(device)


def _regularizer(z, weights):
    # Sum scene losses, never average across B. Adam's epsilon must see the
    # same gradient scale as in the single-scene reference.
    def penalty(d, weight):
        return (weight * torch.sqrt(d.square() + 0.04**2)).sum() / (d.size(1) * d.size(2))

    total = 0.
    for i in (1, 2):
        n = z.shape[i]
        pair = (weights.narrow(i, 0, n - 1) + weights.narrow(i, 1, n - 1)) * 0.5
        center = weights.narrow(i, 1, n - 2)
        total = total + 0.5 * penalty(z.diff(dim=i), pair)
        total = total + penalty(z.diff(n=2, dim=i), center.sqrt())
    return total


def _backward(images, render, z, color, weights, opt):
    z.grad = color.grad = None
    for out, source, crop in render.strips():
        prediction, _ = render(z[:, source], color[:, source])
        error = prediction[:, :, crop] - images[:, :, out]
        ((error.square() * render.inside).sum() / render.count).backward()
    (opt.smooth_weight * _regularizer(z, weights)).backward()
    if opt.radiance_weight:
        roughness = sum(d.square().sum() / d[0].numel()
                        for d in (color.diff(dim=1), color.diff(dim=2)))
        (opt.radiance_weight * roughness).backward()


def _capture(images, render, z, color, weights, opt):
    # Replay the invariant gradient computation across scales. The graph
    # owns the gradient buffers. Keep them attached to the same leaves.
    stream = torch.cuda.Stream(device=z.device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _backward(images, render, z, color, weights, opt)
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        try:
            _backward(images, render, z, color, weights, opt)
        finally:
            graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    return graph


def _optimize(images, render, start, gray, weights, maximum, steps, opt):
    b, h, w = start.shape
    color = torch.nn.Parameter(gray)
    state = start
    z = start.clone().requires_grad_()
    graph = _capture(images, render, z, color, weights, opt) if steps >= 10 else None
    warmup = steps // 10
    n = steps - warmup
    k = len(opt.levels)
    stages = [(0, warmup)] + [(s, n * (i + 1) // k - n * i // k)
                             for i, s in enumerate(opt.levels)]
    for scale, length in stages:
        if not length:
            continue
        geometry = bool(scale and opt.refine_geometry)
        groups = [{"params": [color], "lr": opt.lr_gray}]
        if geometry:
            dh, dw = math.ceil(h / scale), math.ceil(w / scale)
            delta = torch.nn.Parameter(start.new_zeros(b, dh, dw))
            if scale != 1:
                wy = _axis_map(dh, h, start.device)
                wx = _axis_map(dw, w, start.device)
            groups.append({"params": [delta], "lr": opt.lr_z})

            def updated():
                if scale == 1:
                    return (state + delta).clamp(-maximum, maximum)
                # Explicit separable interpolation, fixed reduction order in
                # both directions instead of CUDA bicubic backward atomics.
                x = (delta[..., None] * wx).sum(dim=2)
                change = (x[:, :, None] * wy[None, :, :, None]).sum(dim=1)
                return (state + change).clamp(-maximum, maximum)

        adam = torch.optim.Adam(groups, foreach=False, fused=False)
        for step in range(length):
            decay = 0.55 + 0.45 * math.cos(math.pi * step / length)
            for group, lr in zip(adam.param_groups, (opt.lr_gray, opt.lr_z)):
                group["lr"] = decay * lr
            field = updated() if geometry else state
            with torch.no_grad():
                z.copy_(field)
            if graph is None:
                _backward(images, render, z, color, weights, opt)
            else:
                graph.replay()
            if geometry:
                delta.grad = None
                field.backward(z.grad)
            adam.step()
            with torch.no_grad():
                color.clamp_(0, 1)
        if geometry:
            with torch.no_grad():
                state = updated()
    return state, color.detach()


def _initialize(images, angles, gsd, seeds, opt):
    values = []
    for data, seed in zip(images, seeds):
        sweep, gap = ref._sweep(data, angles, gsd, opt)
        gray = torch.tensor(ref._sample(data, angles, sweep).mean(axis=0), dtype=torch.float32)
        weights = ref._structure(gray, gap, opt)
        gen = torch.Generator().manual_seed(seed)
        gray += torch.randn(gray.shape, generator=gen, dtype=gray.dtype) * 0.0001
        values.append((torch.tensor(sweep, dtype=torch.float32), gray.clamp(0, 1), weights))
    return tuple(torch.stack(v) for v in zip(*values))


def _fit(images, angles, gsd, seeds, steps, device, opt):
    _, _, h, w = images.shape
    maximum = opt.max_abs_m / gsd
    target = torch.tensor(images, device=device, dtype=torch.float32)
    initial, gray, weights = (v.to(device) for v in _initialize(images, angles, gsd, seeds, opt))
    render = _Renderer(h, w, angles, opt, maximum, device)
    with torch.enable_grad():
        z, gray = _optimize(target, render, initial, gray, weights, maximum, steps, opt)
    with torch.no_grad():
        nadir = _Renderer(h, w, [0.], opt, maximum, device)
        mean, opacity = nadir(z, z, camera=False)
        frozen, _ = nadir(initial, initial, camera=False)
        fitted = torch.empty_like(target)
        for out, source, crop in render.strips():
            fitted[:, :, out] = render(z[:, source], gray[:, source])[0][:, :, crop]
        result = dict(mean_m=gsd * mean[:, 0], opacity=opacity[:, 0], fitted=fitted,
                      init_m=gsd * initial, init_mean_m=gsd * frozen[:, 0], centers_m=gsd * z)
        return {k: v.cpu().numpy() for k, v in result.items()}


def _free_mib(device):
    free = torch.cuda.mem_get_info(device)[0] // 2**20
    if sys.platform == "win32":
        # WDDM's per-process CUDA budget can exceed physical free VRAM.
        # This workspace has a single GPU. Take the minimum for multi-GPU hosts.
        try:
            text = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=10)
            free = min(free, *(int(line) for line in text.splitlines()))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise RuntimeError("Cannot verify free physical VRAM with nvidia-smi") from exc
    return free


def _limit(shape, angles, gsd, opt, device):
    _, v, h, w = shape
    layers = 2 * math.ceil(opt.max_abs_m / gsd / opt.layer_px + 0.5) + 2
    # Include activation gradients, temporary buffers and margin for CUDA
    # initialization. Interrupt before starting a batch if headroom is low.
    free = _free_mib(device)
    if free < 2304:
        raise RuntimeError(f"Only {free} MiB free. Keep 2 GiB for the system.")
    budget = min(4096, free - 2432)
    slots = _slot_count(w, angles, opt.max_abs_m / gsd)
    per = max(1, math.ceil(v * h * w * ((288 + 24 * slots) * layers + 1536) / 2**20))
    if budget < per:
        raise RuntimeError("Not enough GPU headroom for this geometry")
    return min(max(1, 32 // v), budget // per)


def fit_scene_batch(images, angles_deg, gsd_m, *, steps=100, seed=0, device="cuda",
                    max_batch=None, **options):
    """Return the six reference arrays, each with a leading scene dimension.

    Input is a CPU array [B,V,H,W], one shared angle vector and scalar pitch.
    A scalar seed is independently reset for every scene. Alternatively supply
    B integer seeds. max_batch caps the internal split, never the result size.
    device="cpu" runs the frozen reference one scene at a time.
    """
    opt = ref._Options(**options)
    if isinstance(images, torch.Tensor):
        if images.device.type != "cpu":
            raise ValueError("provide CPU images to keep input memory bounded")
        images = images.detach().numpy()
    data = np.asarray(images)
    angles = np.asarray(angles_deg, dtype=np.float64)
    if (data.ndim != 4 or len(data) < 1 or min(data.shape[2:]) < 4
            or not np.issubdtype(data.dtype, np.floating) or not np.isfinite(data).all()):
        raise ValueError("expected finite floating [B,V,H,W], B>=1, H,W>=4")
    if (angles.shape != (data.shape[1],) or not (np.abs(angles) < 90).all()
            or np.unique(angles).size < 2):
        raise ValueError("expected one shared vector of distinct view angles in (-90,90)")
    if (not isinstance(gsd_m, Real) or isinstance(gsd_m, bool)
            or not math.isfinite(gsd_m) or gsd_m <= 0):
        raise ValueError("gsd_m must be finite and positive")
    if not isinstance(seed, (Integral, tuple, list, np.ndarray)):
        raise ValueError("expected integer seed or sequence of integer seeds")
    seeds = [seed] * len(data) if isinstance(seed, Integral) else list(seed)
    if (len(seeds) != len(data) or not isinstance(steps, Integral) or steps < 0
            or any(isinstance(x, bool) or not isinstance(x, Integral) for x in [steps, *seeds])):
        raise ValueError("use integer seeds, one per scene, and nonnegative integer steps")
    if max_batch is None:
        max_batch = len(data)
    if not isinstance(max_batch, Integral) or isinstance(max_batch, bool) or max_batch < 1:
        raise ValueError("max_batch must be a positive integer")
    device = torch.device(device)
    if device.type == "cpu":
        results = [ref.fit_scene(im, angles, gsd_m, steps=steps, seed=s, **options)
                   for im, s in zip(data, seeds)]
        return {k: np.stack([r[k] for r in results]) for k in results[0]}
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA required, or select device='cpu' explicitly")
    previous = torch.get_num_threads()
    try:
        if previous > 3:
            torch.set_num_threads(3)
        with torch.cuda.device(device), torch.autocast("cuda", enabled=False), \
                torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True,
                                            allow_tf32=False):
            pieces = []
            i = 0
            while i < len(data):
                size = min(max_batch, _limit(data.shape, angles, gsd_m, opt, device))
                part = slice(i, i + size)
                pieces.append(_fit(data[part].astype(np.float64), angles.tolist(), float(gsd_m),
                                   [int(s) for s in seeds[part]], int(steps), device, opt))
                # A capture has a private allocation pool. Return idle blocks
                # before estimating headroom for the next group on Windows.
                torch.cuda.empty_cache()
                i += size
        return {k: np.concatenate([r[k] for r in pieces]) for k in pieces[0]}
    finally:
        if previous > 3:
            torch.set_num_threads(previous)


fit_scene = fit_scene_batch
