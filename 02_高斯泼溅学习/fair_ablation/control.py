"""Independent ray-intersection control and gradient switches for the locked candidate."""
import os
import sys

sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
HERE = Path(__file__).resolve().parent
PINS = {
    "terrain": "3faa4e2ba675040dde1aa27c1ca2da22a8f3f894610e53cdfe4dcfc0a00c999c",
    "pyramid": "10417c4bdef20cf0a44861f0ce3fccafd15b64aa68751106e9ea1b7fd7a44e91",
    "pyramid_batch": "97706c89d16eec5c1fea6e18558abbea0b2e5976948048c38bc865b0314ff758",
    "curvature": "4eaa06cfaf052cf39d557baefdce39c2d021c27e212acbfa100af7cba9caa23c",
}
GSD = .5
STEPS = 100


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=HERE.parents[1])
    src = (ap.parse_args().repo / "05_算法代码/src").resolve()
    for name, pin in PINS.items():
        if digest(src / "lunargs" / (name+".py")) != pin:
            raise ValueError("dependency drift in "+name)
    sys.path.insert(0, str(src))
    from lunargs import curvature, terrain
    for m in (curvature, curvature.ref, curvature.batch, terrain):
        if Path(m.__file__).resolve().parent != src / "lunargs":
            raise RuntimeError("unexpected source location")
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("thread cap")
    return curvature, terrain


@torch.no_grad()
def segments(u, z, q):
    """Choose a visible segment per output sample. Differentiation resumes after selection."""
    width = u.shape[-1]
    a, b = u[..., :-1], u[..., 1:]
    if (b > a).all():
        return (torch.searchsorted(u.contiguous(), q.expand_as(u).contiguous())-1).clamp(0, width-2)
    # Signed camera depth at fixed detector u increases strictly with z.
    delta = b-a
    safe = delta.abs() > 1.e-7
    t = (q[..., None] - a.unsqueeze(-2)) / torch.where(safe, delta, 1.).unsqueeze(-2)
    valid = (t >= 0) & (t <= 1) & safe.unsqueeze(-2)
    heights = z[..., :-1].unsqueeze(-2) + t*z.diff(dim=-1).unsqueeze(-2)
    first = heights.masked_fill(~valid, -torch.inf).argmax(-1)
    # Outside the projected strip, extend the boundary sample.
    boundary = torch.where(q < u[..., :1], 0, width-2)
    return torch.where(valid.any(-1), first, boundary)


def intersect(z, c, s, q):
    """Solve u=(x-cx)c-z(x)s+cx on the visible piecewise-linear graph."""
    cx = (z.shape[-1]-1)/2
    u = (q - cx) * c - z*s + cx
    j = segments(u, z, q)
    left = u.gather(-1, j)
    diff = u.gather(-1, j+1) - left
    safe = torch.where(diff.abs() > 1.e-7, diff, 1.)
    t = ((q - left) / safe).clamp(0., 1.)
    return j + t


class Pull:
    """Inverse-warped material interpolation, no forward deposits or optical layers."""
    def __init__(self, h, w, angles, opt, maximum, spline=False, dtype=torch.float32):
        self.h, self.w, self.opt = h, w, opt
        a = torch.deg2rad(torch.tensor(angles, dtype=dtype)).view(1, -1, 1, 1)
        self.c, self.s = a.cos(), a.sin()
        self.q = torch.arange(w, dtype=dtype)
        cx = (w-1)/2
        bound = cx*self.c - maximum*self.s.abs() - 2
        self.inside = ((self.q-cx).abs() <= bound.clamp_min(.5))[0]
        self.spline = spline
        n = 1 if spline else math.ceil(2.5 / self.c.min().item())
        self.offset = torch.arange(-n, n+1)
        if spline:
            taps = torch.tensor([.125, .75, .125], dtype=dtype)
        else:
            taps = torch.exp(-.5*(torch.arange(-2, 3, dtype=dtype)/opt.sigma_xy_px).square())
        self.vertical = (taps/taps.sum())[None, None, :, None]
        self.radius = math.ceil(3*opt.detector_sigma_px)
        if self.radius:
            taps = torch.arange(-self.radius, self.radius+1, dtype=dtype)
            f = torch.exp(-.5*(taps/opt.detector_sigma_px).square())
            self.psf = torch.outer(f/f.sum(), f/f.sum())[None, None]

    def strips(self):
        # Same masked sum. A full frame avoids reprocessing halo rows twice.
        yield slice(None), slice(None), slice(None)

    def __call__(self, z, gray, *, camera=True):
        h, w = gray.shape[-2:]
        x = intersect(z[:, None].expand(-1, self.c.numel(), -1, -1), self.c, self.s, self.q)
        idx = x.round().long()[..., None] + self.offset
        d = (idx-x[..., None]).abs()
        if self.spline:
            kernel = torch.where(d <= .5, .75-d.square(), .5*(1.5-d).clamp_min(0).square())
        else:
            kernel = torch.exp(-.5*(d/self.opt.sigma_xy_px).square())
            kernel = kernel * (d*self.c[..., None] <= 2.5)
        kernel *= ((idx >= 0) & (idx < w))
        v = self.vertical
        p = v.shape[-2]//2
        vertical = F.conv2d(gray[:, None], v, padding=(p, 0))
        norm = F.conv2d(torch.ones_like(gray[:, None]), v, padding=(p, 0))
        material = (vertical/norm).expand_as(x)
        samples = material.gather(-1, idx.clamp(0, w-1).flatten(-2)).view_as(idx)
        image = (samples*kernel).sum(-1)/kernel.sum(-1)
        if camera and self.radius:
            a = F.pad(image.reshape(-1, 1, h, w), (self.radius,)*4, mode="replicate")
            image = F.conv2d(a, self.psf).view_as(x)
        return image, None


def initial(cur, images, angles):
    opt = cur.ref._Options(chunk_rows=32, noise_sd=.015, detector_sigma_px=.65)
    data = np.ascontiguousarray(images[None], dtype=float)
    z, g, _ = cur.batch._initialize(data, angles, GSD, [11], opt)
    return data, z, g, opt


def candidate(cur, args, angles, *, zero=False, anchor=False):
    data, z, g, opt = args
    return cur._Descent(data, angles, GSD, torch.zeros_like(z) if zero else z, g, opt,
                        2, .02, True, True, False, anchor)


def classic(cur, args, angles, *, zero=False, spline=False):
    # Construct the numerical state independently; no Gaussian renderer, even at setup.
    data, start, gray, opt = args
    state = cur._Descent.__new__(cur._Descent)
    _, h, w = start.shape
    state.opt = opt
    state.max_z = opt.max_abs_m/GSD
    state.render = Pull(h, w, angles, opt, state.max_z, spline)
    state.order, state.anchor = 2, None
    state.z = (torch.zeros_like(start) if zero else start.clone()).requires_grad_()
    state.gray = gray.clone().requires_grad_()
    state.gray_start = gray
    state.vz, state.vg = torch.zeros_like(start), torch.zeros_like(gray)
    state.outside = (~state.render.inside[0]).float()
    target, info, weights, gains = cur._guidance(data[0], angles, opt.noise_sd, True)
    state.target, state.info, state.w, state.gains = (
        torch.tensor(a[None], dtype=torch.float32) for a in (target, info, weights, gains))
    state.cy, y = cur._dct(h, start.device)
    state.cx, x = cur._dct(w, start.device)
    lap = y[:, None]+x
    sine = abs(math.sin(math.radians(angles[0])))
    state.lam, state.reference = .02*sine, .02*sine*.25**4
    power = np.mean(gaussian_filter(target.mean(0), .7, order=(0, 1))**2)
    a = start.new_tensor([power])[:, None, None].mul_(2).clamp_min_(.0005)*sine**2
    state.inv_z = (a+state.lam*lap**2).reciprocal()
    state.gamma = .015
    state.inv_g = ((-.52*lap).exp()+state.gamma*lap+.05).reciprocal()
    return state


def same_state(a, b):
    for key in ("z", "gray", "w", "info", "gains", "target", "inv_g", "inv_z", "cx", "cy",
                "outside", "gray_start", "vz", "vg"):
        if not torch.equal(getattr(a, key), getattr(b, key)):
            raise ValueError("control mismatch: "+key)
    for key in ("max_z", "order", "anchor", "lam", "gamma", "reference", "opt"):
        if getattr(a, key) != getattr(b, key):
            raise ValueError("control mismatch: "+key)
    if not torch.equal(a.render.inside, b.render.inside):
        raise ValueError("different active pixels")


def prior_paths(cur, state, steps=STEPS):
    """No data gradient, then add the static scan anchor, then switch preconditioner."""
    start = state.z.detach().expand(3, -1, -1)
    z, v = start.clone().requires_grad_(), torch.zeros_like(start)
    x, y = (cur._dct(n, start.device)[1] for n in start.shape[-2:])
    ref_filter = (state.reference + state.lam*(x[:, None]+y)**2).reciprocal()
    filt = torch.cat((state.inv_z, state.inv_z, ref_filter[None]))
    w = state.w.expand_as(z)
    for _ in range(steps):
        z.grad = None
        loss = state.lam*cur._prior(z, w, 2)
        loss = loss + .5*state.reference*(z[1:]-start[1:]).square().sum()
        loss.backward()
        with torch.no_grad():
            v.mul_(.78).add_(state._solve(z.grad, filt), alpha=-.55)
            z.add_(v.clamp(-.4, .4)).clamp_(-state.max_z, state.max_z)
    return z.detach()


def infer(cur, images, angles):
    args = initial(cur, images, angles)
    gs, pull = candidate(cur, args, angles), classic(cur, args, angles)
    same_state(gs, pull)
    methods = dict(init=args[1][0].numpy()*GSD)
    ref = prior_paths(cur, pull)
    for k, z in zip(("prior", "anchor_same", "anchor_ref"), ref, strict=True):
        methods[k] = z.numpy()*GSD
    for key, state in (("pull", pull), ("spline", classic(cur, args, angles, spline=True)),
                       ("pull_zero", classic(cur, args, angles, zero=True)),
                       ("gs_zero", candidate(cur, args, angles, zero=True)), ("gs", gs)):
        state.run(STEPS)
        methods[key] = state.z.detach()[0].numpy()*GSD
    read = gs.read(args[1], GSD)
    methods["nadir"] = np.where(read["opacity"][0] >= .5, read["mean_m"][0], np.nan)
    if not np.array_equal(read["centers_m"][0], methods["gs"]):
        raise ArithmeticError("unexpected readout")
    return methods
