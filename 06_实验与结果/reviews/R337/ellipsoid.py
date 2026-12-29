"""R337. Pinhole splats with a full rank shape and fixed world X,Y. CPU only."""
import os
from pathlib import Path
import sys

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np
import torch as t

t.set_num_threads(1)
t.set_num_interop_threads(1)
t.set_default_dtype(t.float64)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "05_算法代码" / "stereo_gs"))
import scene41 as scene

F = 96.
CX, CY = 63.5, 47.5
LIMIT = .75
CUTOFF = 1/255
ARMS = ("C", "R", "P", "F2", "HC", "HP", "HF2")
SNAP = (0, 1, 10, 40)
GRID = scene.K.grid()
MASK = scene.masks()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def tensor(x):
    return t.as_tensor(x, dtype=t.float64)


def eyes(image):
    return t.stack((image[0, 26:70, 58:102], image[1, 26:70, 26:70])).reshape(-1, 1)


def layout(zmap):
    # All central rays in both eyes. Candidate IDs are row-major, also at ties.
    z0 = zmap.ravel()
    eye, y, x = np.mgrid[:2, 26:70, 58:102].reshape(3, -1, 1)
    dy, dx = np.mgrid[-5:6, -8:9].reshape(2, 1, -1)
    ids = ((y+dy)*128+x+dx).astype(np.int64)
    z = z0[ids]
    gx = (x+dx-CX)*z - 960*eye
    gy = (y+dy-CY)*z
    rx, ry = x-CX-32*eye, y-CY
    # Each projected coordinate stays inside its two endpoint values.
    lo, hi = z-LIMIT, z+LIMIT

    def distance(g, r):
        p, q = g/lo-r, g/hi-r
        return np.maximum(np.minimum(p, q), 0.) + np.maximum(np.minimum(-p, -q), 0.)

    lam = (z/lo)**2*(.70**2 + .32**2*(gx**2+gy**2)/(F*lo)**2) + .3
    keep = distance(gx, rx)**2 + distance(gy, ry)**2 <= 2*np.log(.68/CUTOFF)*lam+1e-10
    active = keep.sum(1)
    valid = np.arange(active.max())[None, :] < active[:, None]
    packed = np.zeros_like(valid, dtype=np.int64)
    packed[valid] = ids[keep]
    return t.from_numpy(packed), t.from_numpy(valid), tensor(rx), tensor(ry), tensor(eye)


class Field:
    def __init__(self, zmap, image):
        require(29.39 <= zmap.min() <= zmap.max() <= 31.81, "initial domain")
        self.i, self.valid, self.rx, self.ry, eye = layout(zmap)
        self.target = eyes(image)
        self.z0 = tensor(zmap.ravel())
        self.color = image[0].flatten()[self.i]
        self.gx = tensor((GRID[0]-CX).ravel()*zmap.ravel())[self.i] - 960*eye
        self.gy = tensor((GRID[1]-CY).ravel()*zmap.ravel())[self.i]
        # gx, gy are f*(center-camera) in the two transverse coordinates.
        self.s2 = (.70*self.z0[self.i])**2
        self.w = self.rx**2 + self.ry**2 + (F*.70/.32)**2
        self.sigma = (self.s2/self.w).sqrt()
        self.c2 = (.32/(F*.70))**2

    def state(self, z):
        # True 3-D ellipsoids, projected screen covariance through pinhole Jacobian.
        h = z[self.i]
        x, y = self.gx/h, self.gy/h
        dx, dy = x-self.rx, y-self.ry
        beta0 = self.s2/h.square()
        beta, gamma = beta0+.3, self.c2*beta0
        radial = gamma*(x*dx+y*dy).square()/(beta+gamma*(x*x+y*y))
        screen = (dx.square()+dy.square()-radial)/beta
        alpha = .68*(-.5*screen).exp()
        on = self.valid & (alpha.detach() >= CUTOFF)
        with t.no_grad():
            # Multiply transverse coordinates by f to avoid tiny denominators.
            vx, vy = self.gx-self.rx*h, self.gy-self.ry*h
            dot = self.rx*vx+self.ry*vy
            peak = h + dot/self.w
            miss = (vx*vx+vy*vy-dot.square()/self.w)/self.s2
        return alpha, on, h.detach(), peak, miss

    def order(self, state, arm):
        _, on, center, peak, miss = state
        if arm[0] == "H":
            on = on & (miss <= 4.)
            arm = arm[1:]
        if arm.startswith("F"):
            key = peak - self.sigma*(float(arm[1:])**2-miss).clamp_min(0).sqrt()
        else:
            key = {"C": center, "R": -center, "P": peak}[arm]
        perm = t.argsort(key.masked_fill(~on, t.inf), dim=1, stable=True)
        return on, perm

    def compose(self, state, order):
        alpha, _, center, _, _ = state
        on, perm = order
        a = t.gather(alpha.masked_fill(~on, 0.), 1, perm)
        trans = (1.-a).cumprod(dim=1)
        coeff = a*t.cat((t.ones_like(a[:, :1]), trans[:, :-1]), dim=1)
        image = (coeff*self.color.gather(1, perm)).sum(1, keepdim=True)
        return image, coeff

    def render(self, z, arm):
        s = self.state(z)
        o = self.order(s, arm)
        image, coeff = self.compose(s, o)
        return image, s, o, coeff

    def read(self, z, state):
        o = self.order(state, "C")
        _, w = self.compose(state, o)
        weight = w.sum(1)
        depth = (w*z[self.i].gather(1, o[1])).sum(1)/weight.clamp_min(1e-15)
        return depth.view(2, 44, 44)[0], weight.view(2, 44, 44)[0]


def step(z, start, grad, mom, var, index):
    # Standard bias-corrected Adam, no weight decay. Outside the autograd tape.
    mom.mul_(.9).add_(grad, alpha=.1)
    var.mul_(.999).addcmul_(grad, grad, value=.001)
    step = .01875*(mom/(1-.9**index))/((var/(1-.999**index)).sqrt()+1e-8)
    return start+(z-step-start).clamp(-LIMIT, LIMIT)


def field(seed, truth, bias):
    image = tensor(scene.stereo(seed, truth))
    return Field(scene.surface(*GRID, truth+bias), image)
