"""Isolated CPU factorial. No imports from the main reconstruction package."""
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "fair_ablation/control.py"
PULL_PIN = "32034a6c55ea778302519aa10df6bea32336b6e573f04d9dcc0234ba72f59060"
TERRAIN_PIN = "3faa4e2ba675040dde1aa27c1ca2da22a8f3f894610e53cdfe4dcfc0a00c999c"


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def frozen(path, pin, name):
    if digest(path) != pin:
        raise ValueError("source mismatch in "+name)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Only reuse the previously audited inverse camera, which sets Torch CPU threads to one.
Pull = frozen(OLD, PULL_PIN, "fixed_pull").Pull
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
import torch
import torch.nn.functional as F

if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
    raise RuntimeError("CPU thread cap")
GSD, NOISE, MAXIMUM = .5, .015, 6.
STEPS = (25, 100)


def camera(h, w, angle):
    return Pull(h, w, (-angle, angle), SimpleNamespace(detector_sigma_px=.65, sigma_xy_px=.5),
                MAXIMUM)


class Layers:
    """Full-frame forward splat with compact optical layers and normalized absorption."""
    def __init__(self, cam):
        self.camera = cam
        self.w, self.h = cam.w, cam.h
        self.c, self.s = cam.c[0], cam.s[0]
        self.offset = torch.arange(-2, 3)
        self.row = torch.arange(self.h)[None, :, None, None]*self.w

    def __call__(self, z, gray):
        cam, w, h = self.camera, self.w, self.h
        cx = (w-1)/2
        u = cx + (cam.q-cx)*self.c - z*self.s
        col = u.round().long()[..., None] + self.offset
        weight = torch.exp(-.5*((u[..., None]-col)/(.5*self.c[..., None])).square())
        weight = weight*((col >= 0) & (col < w))
        top = math.ceil(z.detach().max().item()+.5)
        layer = top-z-.5
        i = layer.floor().long()
        fraction = (layer-i)[..., None]
        n = int(i.max())+2
        pix = col.clamp(0, w-1) + self.row + i[..., None]*(h*w)
        index = torch.cat([pix, pix+h*w], -1).flatten(1)
        masses = torch.cat([weight*(1-fraction), weight*fraction], -1)
        values = torch.stack((masses, masses*gray[..., None])).flatten(2)
        bins = z.new_zeros(2, 2, n*h*w)
        bins.scatter_add_(2, index[None].expand_as(values), values)
        # Separable vertical material kernel with zero extension.
        t = cam.vertical.flatten()
        v = F.pad(bins.view(2, 2, n, h, w), (0, 0, 2, 2))
        tau, energy = (t[2]*v[..., 2:-2, :] + t[1]*(v[..., 1:-3, :]+v[..., 3:-1, :])
                       + t[0]*(v[..., :-4, :]+v[..., 4:, :])).unbind()
        prefix = torch.cumsum(tau, dim=1)
        alpha = -torch.expm1(-tau)
        ratio = torch.where(tau < 1.e-4, 1-.5*tau, alpha/tau.clamp_min(1.e-4))
        color = (torch.exp(tau-prefix)*ratio*energy).sum(1)
        projected = color/(-torch.expm1(-prefix[:, -1])).clamp_min(1.e-8)
        image = F.conv2d(F.pad(projected[:, None], (cam.radius,)*4, mode="replicate"), cam.psf)
        return image[:, 0]


def scan(images, angle):
    """Raw symmetric plane sweep, 5x5 patch cost, cubic interpolation, fixed gray jitter."""
    _, h, w = images.shape
    cx = (w-1)/2
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    y = np.arange(h).reshape(h, 1)
    x = (np.arange(w)-cx)*c
    zz = np.linspace(-3., 3., 61) / GSD
    impulse = np.zeros(33)
    impulse[16] = 1.
    phase = np.linspace(0, 1, 257)
    power = np.sum(map_coordinates(impulse, [np.arange(4, 29)+phase[:, None]], order=3)**2, 1)

    def sample(z):
        obs, gain = [], []
        for frame, sine in zip(images, (-s, s), strict=True):
            u = x-z*sine+cx
            coords = np.broadcast_arrays(y, u)
            obs.append(map_coordinates(frame, coords, order=3, mode="nearest"))
            gain.append(np.interp(u % 1, phase, power))
        return np.stack(obs), np.mean(gain, axis=0)

    sampled, variance = sample(zz[:, None, None])
    cost = uniform_filter(sampled.var(0, ddof=1) - NOISE**2*variance, (1, 5, 5))
    weights = np.exp(-(cost-cost.min(0))/(NOISE**2*8/25))
    start = gaussian_filter(np.average(np.broadcast_to(zz[:, None, None], weights.shape),
                                       axis=0, weights=weights), .9)
    gray = torch.tensor(sample(start)[0].mean(0), dtype=torch.float32)
    gray += .0001*torch.randn((h, w), generator=torch.Generator().manual_seed(11))
    return torch.tensor(start, dtype=torch.float32), gray.clamp(0, 1)


def guidance(data, angle, gains):
    target = data*gains[:, None, None]
    f = target.mean(0)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    derivative = gaussian_filter(f, 2., order=(0, 1))
    impulse = np.zeros((17, 17))
    impulse[8, 8] = 1
    kernel = gaussian_filter(impulse, 2., order=(0, 1))
    noise = NOISE**2*(gains**2).sum()
    power = gaussian_filter(derivative**2, 4.)-.25*noise*(kernel**2).sum()
    x = np.arange(f.shape[1])
    u = (x-x.mean())*c+x.mean()
    info = np.maximum([np.interp(u, x, row) for row in power], 0.)*(2*s)**2/noise
    relative = info/max(np.median(info), 1.e-6)
    w = .003+.997/(1+(relative/2.)**6)
    a = max(2*np.mean(gaussian_filter(f, .7, order=(0, 1))**2), .0005)*s**2
    return torch.tensor(target, dtype=torch.float32), torch.tensor(w, dtype=torch.float32), a


def cosine(n):
    j = torch.arange(n, dtype=torch.float64)
    m = torch.cos((math.pi/n)*j[:, None]*(j[None]+.5))*math.sqrt(2/n)
    m[0] /= math.sqrt(2)
    return m.float(), (2-2*torch.cos(j*math.pi/n)).float()


def hessian(z, w):
    xx, yy = z.diff(n=2, dim=1), z.diff(n=2, dim=0)
    mixed = z.diff(dim=1).diff(dim=0)
    edge = w[:, 1:]+w[:, :-1]
    corner = (edge[1:]+edge[:-1])*.25
    return (.5*(xx.square()*w[:, 1:-1]).sum() + .5*(yy.square()*w[1:-1]).sum()
            + (mixed.square()*corner).sum())


class Scene:
    def __init__(self, frames, angle):
        data = np.asarray(frames, dtype=np.float64)
        if (data.ndim != 3 or len(data) != 2 or not np.isfinite(data).all()
                or not 0 < angle < 30 or data.min() < 0 or data.max() > 1):
            raise ValueError("invalid input")
        h, w = data.shape[1:]
        self.z0, self.c0 = scan(data, angle)
        self.cam = camera(h, w, angle)
        self.gs = Layers(self.cam)
        med = np.median(data, axis=(1, 2)).clip(min=.01)
        self.paths = [guidance(data, angle, g) for g in (np.ones(2), np.sqrt(med.prod())/med)]
        self.k = .02*math.sin(math.radians(angle))
        self.a0 = self.k*.25**4
        self.y, ly = cosine(h)
        self.x, lx = cosine(w)
        rho = ly[:, None]+lx
        self.inv_g = ((-.52*rho).exp()+.015*rho+.05).reciprocal()
        # Always retain this algorithmic preconditioner even when objective H=0.
        self.inv_z = [(a+self.k*rho.square()).reciprocal() for _, _, a in self.paths]

    def solve(self, grad, filt):
        return self.y.T @ (((self.y @ grad) @ self.x.T)*filt) @ self.x

    def fit(self, renderer, target, anchor, curvature, weight, precision, *,
            checkpoints=STEPS, detached=False):
        z = self.z0.clone().requires_grad_()
        gray = self.c0.clone().requires_grad_()
        vz, vg = torch.zeros_like(z), torch.zeros_like(gray)
        images, w = self.paths[target][0], self.paths[weight][1]
        inv = self.inv_z[precision]
        mask = self.cam.inside
        outside = (~mask[0]).float()
        outputs = {}
        for step in range(1, max(checkpoints)+1):
            z.grad = gray.grad = None
            if renderer != "none":
                field = z.detach() if detached else z
                if renderer == "gs":
                    fitted = self.gs(field, gray)
                elif renderer == "pull":
                    fitted = self.cam(field[None], gray[None])[0][0]
                else:
                    raise ValueError(renderer)
                r = (fitted-images)/.04
                loss = .5*.04**2*((torch.sqrt(1+r.square())-1)*mask).sum()
                loss += .0075*(gray.diff(dim=1).square().sum()+gray.diff(dim=0).square().sum())
                loss += .1*((gray-self.c0).square()*outside).sum()
                loss.backward()
            if anchor:
                (.5*self.a0*(z-self.z0).square().sum()).backward()
            if curvature:
                (self.k*hessian(z, w)).backward()
            with torch.no_grad():
                if z.grad is not None:
                    vz.mul_(.78).add_(self.solve(z.grad, inv), alpha=-.55)
                    z.add_(vz.clamp(-.4, .4)).clamp_(-MAXIMUM, MAXIMUM)
                if gray.grad is not None:
                    vg.mul_(.35).add_(self.solve(gray.grad, self.inv_g), alpha=-.75)
                    gray.add_(vg.clamp(-.05, .05)).clamp_(0, 1)
                if step in checkpoints:
                    if not (torch.isfinite(z).all() and torch.isfinite(gray).all()):
                        raise ArithmeticError("nonfinite fit")
                    outputs[step] = z.numpy().copy()*GSD
        return outputs
