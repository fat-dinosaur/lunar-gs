"""Independent real-valued E027 geometry on manufactured arrays, metres."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
N = 65
GRID = np.arange(N) - 32
S, E = np.meshgrid(1.5 * GRID, 1.5 * GRID, indexing="ij")
VALID = np.ones_like(E, bool)
CENTER = S**2 + E**2 <= 24.**2
PLANES = np.stack((np.ones_like(E), E, S))
PLANES /= np.linalg.norm(PLANES, axis=(1, 2), keepdims=True)
sys.path.insert(0, str(ROOT/"05_算法代码"))
try:
    import paired_innovation
finally:
    sys.path.pop(0)
if Path(paired_innovation.__file__).resolve() != ROOT/"05_算法代码/paired_innovation/__init__.py":
    raise ImportError("baseline path mismatch")


def plane(y):
    p, ok = paired_innovation._plane(y, VALID, E, S)
    if not ok.all():
        raise ArithmeticError("baseline unavailable")
    return p


def detrend(z):
    return z - np.einsum("k,kij->ij", np.einsum("kij,ij->k", PLANES, z), PLANES)


def four(z):
    e = detrend(z)
    mean = sum(e[i:i+63, j:j+63] for i in range(3) for j in range(3))/9.
    dx = mean[:, 4:] - mean[:, :-4]
    dy = mean[4:] - mean[:-4]
    x, y = dx[CENTER[1:-1, 3:-3]], dy[CENTER[3:-3, 1:-1]]
    return [np.mean(e**2), ((dx**2).sum() + (dy**2).sum())/7434,
            np.mean(e[CENTER]**2), (x@x + y@y)/(x.size + y.size)]


def axes():
    inside = np.abs(np.arange(2, 63)[:, None] - np.arange(N)) <= 2
    w = inside / inside.sum(axis=0)
    mass = w.sum(axis=1, keepdims=True)
    centered = GRID - (w * GRID).sum(axis=1, keepdims=True) / mass
    a = w / np.sqrt(mass)
    b = w*centered / np.sqrt((w*centered**2).sum(axis=1, keepdims=True))
    return a.T@a, b.T@b


F, G = axes()


def gram(z):
    return (z - (F+G)@z@F - F@z@G)/N**2


def inner(x, y):
    return float((x*y).sum())


def rms(x):
    return np.sqrt(max(inner(x, gram(x)), 0.))


def losses(p, x, align):
    d = p-x
    return np.array([*four(d), inner(d, gram(d)), inner(d, align)**2])


def kernel(k):
    t = 2*np.pi*k/N
    return 16 + 12*np.cos(t) + 2*np.cos(2*t)


def spectrum(ky, kx, t=1.):
    row, col = kernel(ky), kernel(kx)
    a = .65*row*col/330.
    b = .975*row*col**2/np.sqrt(330.*201670.)
    return np.sqrt((1.-t)*a*a+t*b*b)


def noise_sd(t=1.):
    k = np.fft.fftfreq(N)*N
    return spectrum(k[:, None], k, t)


def distance(x, t=1.):
    return float(np.linalg.norm(np.fft.fft2(x, norm="ortho")/noise_sd(t)))


def tone(ky=13, kx=0, sine=False):
    phase = 2*np.pi*(ky*S+kx*E)/(1.5*N)
    return np.sin(phase) if sine else np.cos(phase)


def rough_limit(length):
    band = int(np.floor(np.log2(length/4.5)))
    if not 0 <= band < 4:
        raise ValueError(length)
    bands = np.array([7.5, 12., 24., 48.])
    bands[band] = length
    return 2*length**.55*np.sqrt(2./(6*np.sum(bands**1.1)))


def crater():
    v = S/.8
    radius = np.hypot(E, v)/(16*(1+.055*np.cos(3*np.arctan2(v, E))))
    def bump(z):
        return np.maximum(1-z*z, 0.)**2
    return -bump(radius/1.05)+.23*bump((radius-1)/.21)
