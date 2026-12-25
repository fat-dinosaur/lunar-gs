"""Per-detector scanlines for two arbitrary constant local slope vectors."""
import math
import numpy as np
import torch
from torch.nn import functional as F
from relief_update import relief_update as old
from anisotropic_control import scanline as horizontal
from relief_inverse import relief_inverse as inverse

LIMIT = 14.
SIGMA = .60
SIDE = math.exp(-.5/SIGMA**2)
FORWARD = ("legacy", "line", "direct")
METHODS = (*FORWARD, "inverse")


def basis(s):
    length = math.hypot(*s)
    if length == 0.:
        return np.array([1., 0.]), np.array([0., 1.]), 0.
    sign = 1. if (s[0] if abs(s[0]) > 1.e-14 else s[1]) >= 0 else -1.
    e = np.asarray(s)/(sign*length)
    return e, np.array([-e[1], e[0]]), sign*length


def geometry(slopes, n, gsd):
    s = old._array(slopes, "slopes")
    if (s.shape != (2, 2) or not np.isfinite(s).all() or not math.isfinite(gsd)
            or gsd <= 0. or not 12 <= n <= 128 or LIMIT/gsd > 24
            or LIMIT*np.max(np.linalg.norm(s, axis=1))/gsd > 8):
        raise ValueError("check [2,2] constant slopes, pitch, tile and displacement budget")
    return s


def _nadir(c):
    image = c[None]
    for axis in (1, 2):
        image = (horizontal._kernel_sum(image, axis, SIDE)
                 / horizontal._kernel_sum(torch.ones_like(image), axis, SIDE))
    return image[0]


def _kernel(distance):
    edge = ((2-distance.abs())*2).clamp(0., 1.)
    return torch.exp(-.5*(distance/SIGMA).square())*(edge.square()*(3-2*edge))


def _stencil(x, order):
    # Lagrange interpolation at the sample phase. Exact for polynomials
    # through degree order-1 in exact arithmetic on a complete stencil.
    j = np.arange(order)+math.floor(x)-(order//2-1)
    w = np.ones(order)
    for i in range(order):
        keep = np.arange(order) != i
        w[i] = np.prod((x-j[keep])/(j[i]-j[keep]))
    return j, w


class _Direct:
    """Anchor all quadratures on the physical detector, no image rotation."""
    def __init__(self, slopes, n, gsd, dtype):
        self.n = n
        self.gsd = gsd
        self.k = math.ceil(2+LIMIT*np.linalg.norm(slopes, axis=-1).max()/gsd)
        self.radius = self.k+4
        self.shape = (2, 3, 2*self.k+1, n, n)
        if math.prod(self.shape) > 2_100_000:
            raise ValueError("reduce tile size or maximum displacement")
        self.t = torch.arange(-self.k, self.k+1, dtype=dtype)[None, None, :, None, None]
        self.layer_offset = math.ceil(.5*LIMIT/gsd)+1
        self.bins = 2*self.layer_offset+3
        if 6*self.bins*n*n > 4_000_000:
            raise ValueError("reduce depth volume")
        r = self.radius
        # Fixed linear stencil maps per sub-ray and along-line sample.
        weights = np.zeros((2, *self.shape[:3], 2*r+1, 2*r+1))
        y, x = np.mgrid[:n, :n]
        inside = np.zeros(self.shape, dtype=bool)
        signed = []
        for i, s in enumerate(slopes):
            e, normal, length = basis(s)
            signed.append(length)
            for j, offset in enumerate((-1, 0, 1)):
                for a, t in enumerate(range(-self.k, self.k+1)):
                    dx, dy = offset*normal+t*e
                    inside[i, j, a] = ((x+dx >= -1.e-10) & (x+dx <= n-1+1.e-10)
                                        & (y+dy >= -1.e-10) & (y+dy <= n-1+1.e-10))
                    for chan, order in enumerate((2, 6)):
                        col, wx = _stencil(dx, order)
                        row, wy = _stencil(dy, order)
                        weights[chan, i, j, a][np.ix_(row+r, col+r)] = np.outer(wy, wx)
        self.filter = torch.tensor(weights.reshape(2, -1, (2*r+1)**2), dtype=dtype)
        self.inside = torch.from_numpy(inside)
        self.a = torch.tensor(signed, dtype=dtype)[:, None, None, None, None]
        self.zero = [i for i, v in enumerate(signed) if v == 0.]
        transverse = torch.tensor([SIDE, 1., SIDE], dtype=dtype)[None, :, None, None]
        transverse = transverse*self.inside[:, :, self.k]
        self.psf = transverse/transverse.sum(dim=1, keepdim=True)

    def __call__(self, h, c):
        # Fixed detector offsets. Explicit patch extraction and matrix
        # products avoid observed cross-process variation of grouped conv2d.
        # No true ray position is provided.
        field = torch.stack((h, c))[None]
        padded = F.pad(field, (self.radius,)*4, mode="replicate")
        patches = F.unfold(padded, 2*self.radius+1).reshape(2, -1, self.n**2)
        sampled = torch.bmm(self.filter, patches)
        z, radiance = sampled.view(2, *self.shape).unbind()
        z = z/self.gsd
        distance = self.t+self.a*z
        phase = distance-distance.floor()
        norm = sum(_kernel(phase-d) for d in (-1, 0, 1, 2))
        weight = _kernel(distance)*self.inside/norm

        layer = .5-.5*z
        near = layer.floor()
        frac = layer-near
        index = near.long()+self.layer_offset
        slots = torch.cat((index, index+1), 2)
        mass = torch.cat((weight*(1-frac), weight*frac), 2)

        def deposit(x):
            volume = h.new_zeros((2, 3, self.bins, self.n, self.n))
            return volume.scatter_add_(2, slots, x)

        centre = radiance[:, :, self.k]
        ac = radiance-centre[:, :, None]
        tau = deposit(mass)
        energy = deposit(mass*torch.cat((ac, ac), 2))
        accum = tau.cumsum(2)
        factor = (tau-accum).exp()*torch.where(
            tau < 1.e-4, 1-.5*tau, -torch.expm1(-tau)/tau.clamp_min(1.e-4))
        opacity = -torch.expm1(-accum[:, :, -1])
        lines = centre+(energy*factor).sum(2)/opacity.clamp_min(1.e-7)
        out = (self.psf*lines).sum(1)
        gap = ((opacity < 1.e-7) & (self.psf > 0)).any(1)
        if self.zero:
            out = torch.stack([_nadir(c) if i in self.zero else out[i] for i in range(2)])
        return out, gap


class _Rotate:
    """Adapt the unchanged horizontal line renderer to each view separately."""
    def __init__(self, slopes, n, gsd, dtype):
        self.gsd = gsd
        self.ops = []
        for s in slopes:
            e, normal, length = basis(s)
            axis = bool((e == 0.).any())
            size = n if axis else n+2*math.ceil((n-1)*(.5*math.sqrt(2)-.5)+2)
            matrix = torch.tensor(np.stack((e, normal)), dtype=dtype)
            def positions(k):
                t = torch.arange(k, dtype=dtype)-(k-1)*.5
                y, x = torch.meshgrid(t, t, indexing="ij")
                return torch.stack((x, y), dim=-1).reshape(1, -1, 2)
            src = positions(size)@matrix+(n-1)*.5
            dst = positions(n)@matrix.T+(size-1)*.5
            horizontal_s = torch.tensor([[length, 0.]]*2, dtype=dtype)
            op = horizontal._Rows(horizontal_s, torch.ones((size, size), dtype=torch.bool),
                                  SIGMA, "line")
            self.ops.append((length, op, src, dst, size, n))

    def __call__(self, h, c):
        out, gap = [], []
        for length, op, src, dst, size, n in self.ops:
            if length == 0.:
                out.append(_nadir(c))
                gap.append(torch.zeros_like(h, dtype=torch.bool))
                continue
            # Keys cubic both ways with border extension to circumscribed square.
            warped = inverse._pull(torch.stack((h, c)), src.expand(2, -1, -1), "cubic")
            z, gray = warped.view(2, size, size).unbind()
            frame, alpha, _ = op.render(z/self.gsd, gray)
            out.append(inverse._pull(frame[:1], dst, "cubic").view(n, n))
            holes = (alpha[:1] < 1.e-7).to(h.dtype)
            gap.append(inverse._pull(holes, dst, "linear").view(n, n) > 0.)
        return torch.stack(out), torch.stack(gap)


def operator(method, slopes, n, gsd, dtype):
    s = geometry(slopes, n, gsd)
    if method == "direct":
        return _Direct(s, n, gsd, dtype)
    if method == "line":
        return _Rotate(s, n, gsd, dtype)
    if method != "legacy":
        raise ValueError("choose legacy, line or direct")
    model = old._Splat(torch.tensor(s, dtype=dtype), torch.ones((n, n), dtype=torch.bool), SIGMA)

    def original(height, gray):
        frame, alpha, _ = model.render(height/gsd, gray)
        return frame, alpha < 1.e-7
    return original


def render(height_m, gray, slopes, gsd_m=2., *, method="direct"):
    """Return differentiable frames and a native gap flag for each camera."""
    if (not isinstance(height_m, torch.Tensor) or not isinstance(gray, torch.Tensor)
            or height_m.device.type != "cpu" or gray.device.type != "cpu"
            or height_m.dtype not in (torch.float32, torch.float64) or height_m.dtype != gray.dtype
            or height_m.ndim != 2 or height_m.shape != gray.shape or len(gray) != gray.shape[1]
            or not torch.isfinite(height_m).all() or not torch.isfinite(gray).all()
            or float(height_m.detach().abs().max()) > LIMIT):
        raise ValueError("complete finite CPU square fields with matching dtype, abs(h)<=14")
    return operator(method, slopes, len(gray), gsd_m, gray.dtype)(height_m, gray)
