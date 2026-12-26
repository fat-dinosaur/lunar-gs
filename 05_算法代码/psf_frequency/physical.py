"""PF01 synthetic affine geometry and independent physical screen reference."""
import os
import sys

for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True

from pathlib import Path
import math
import numpy as np
from scipy.special import erf

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path[:0] = [str(CODE/"positive_splat"), str(CODE)]
from psf_study import sample
import psf_quadrature as quad
import psf_baseline as inv

for module, rel in ((sample, "psf_study/sample.py"), (quad, "psf_quadrature/__init__.py"),
                    (inv, "psf_baseline/__init__.py")):
    if Path(module.__file__).resolve() != CODE/rel:
        raise ImportError("unexpected E017 implementation")

METHODS = sample.SAMPLE+quad.METHODS+inv.METHODS
PRIMARY = "positive5"
SCALES = (.9, 1., 1.2, 1.25)
OFFSETS = ((0., 0.), (.11, -.29), (.25, .4), (-.43, .17))
ANGLES = ((1., 0.), (.8, .6))
FREQUENCIES = np.arange(4, 81)/100.
PHASES = np.arange(8)*np.pi/8.
SIGN = np.array([-1, 1])
STEP = .02
GRID = np.array([(i, j) for j in range(-18, 19) for i in range(-18, 19)], dtype=float)
PIXELS = np.array([(i, j) for j in range(-1, 2) for i in range(-4, 5)], dtype=float)


def positions(sc, offset):
    return .9*PIXELS+np.array([sc, 1.])*offset


def projection(sc, t=0.):
    # h=1 m. dP is the derivative per m.
    V = np.broadcast_to([-.6, 0.], (37, 37, 2))
    P = (GRID*[sc, 1.]).reshape(V.shape)+t*V
    return P, V


def transfer(f):
    u = 2*np.pi*.75*f
    return (np.exp(-u*u/2)*erf((8.+1j*u)/math.sqrt(2.)).real
            /math.erf(8./math.sqrt(2.))*np.sinc(.9*f))


def frequency(sc, direction, nu):
    return np.asarray(nu)[..., None]*(np.asarray(direction)/[sc, 1.])


def exact(sc, sites, direction, nu, phase, tau=0.):
    # nu and phase may be scalars or vectors of the same length.
    f = frequency(sc, direction, nu)
    B = .46*np.prod(transfer(f), axis=-1)
    omega = 2*np.pi*.6*f[..., 0]
    chi = 2*np.pi*(f@sites.T)+np.asarray(phase)[..., None]
    angle = chi+np.asarray(omega*tau)[..., None]
    y = .5+B[..., None]*np.cos(angle)
    j = -(omega*B)[..., None]*np.sin(angle)
    return y, j, B, omega


def fit(name, P, dP, q):
    mod = sample if name in sample.SAMPLE else (quad if name in quad.METHODS else inv)
    return mod.fit(P, dP, q, 1., area=True, method=name)


def bank(sc, offset, methods=METHODS, t=0.):
    """Weights for all sites. No truth coordinates enter fit."""
    sites = positions(sc, offset)
    P, dP = projection(sc, t)
    results, failures = {}, []
    for name in methods:
        kernels = []
        for i, q in enumerate(sites):
            try:
                k = fit(name, P, dP, q)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                failures.append([name, sc, offset, t, i, str(exc)])
                continue
            kernels.append(k)
        if len(kernels) == len(sites):
            results[name] = kernels
    return results, failures


def diagnostics(k):
    return dict(support=len(k.w), negative=float(np.maximum(0., -k.w).sum()),
                minimum=float(min(k.w)), tangent_mass=float(np.linalg.norm(k.dw, 1)),
                condition=float(k.condition), partition=abs(float(k.w.sum()-1)),
                dpartition=abs(float(k.dw.sum())))


def apply(kernels, c):
    """Apply directly, using the public common pivot rule."""
    rows = []
    for k in kernels:
        a = c[k.index]
        pivot = a[np.argmax(abs(k.w))]
        rows.append([pivot+k.w@(a-pivot), k.dw@(a-pivot)])
    return np.array(rows).T


def over_modes(kernels, direction):
    """All 77 frequencies x eight phases. Subtract the same pivot in the basis."""
    plane = GRID@np.asarray(direction)
    rays = np.exp(2j*np.pi*plane[:, None]*FREQUENCIES)
    phase = np.exp(1j*PHASES)
    result = []
    for k in kernels:
        points = rays[np.ravel_multi_index(k.index, (37, 37))]
        pivot = points[np.argmax(abs(k.w))]
        diff = points-pivot
        val = pivot+k.w@diff
        grad = k.dw@diff
        result.append([.5+.46*np.real(val[:, None]*phase), .46*np.real(grad[:, None]*phase)])
    return np.array(result).transpose(1, 2, 3, 0).reshape(2, -1, len(kernels))


def validation():
    # Physical reference cross check by real integral, independent of complex erf.
    xs, mass = np.polynomial.legendre.leggauss(112)
    normal = mass*np.exp(-.5*(8*xs)**2)
    normal /= normal.sum()
    f = np.unique(np.concatenate([frequency(s, e, FREQUENCIES).ravel()
                                  for s in SCALES for e in ANGLES]))
    values = (np.cos(2*np.pi*np.outer(f, 6*xs))@normal)*(
                np.cos(2*np.pi*np.outer(f, .45*xs))@(mass/2))
    gap = max(abs(values-transfer(f)))
    tail = max(abs(transfer(f)-np.exp(-.5*(2*np.pi*.75*f)**2)*np.sinc(.9*f)))
    if gap > 1.e-12 or tail > 5.e-15:
        raise ArithmeticError("physical MTF disagreement")
    x, epsilon = positions(1.2, OFFSETS[1]), 1.e-5
    series = {}
    failures = []
    for t in (-epsilon, 0., epsilon):
        banks, er = bank(1.2, OFFSETS[1], t=t)
        failures += er
        series[t] = banks
    fd = {}
    for name in (*METHODS, "truth"):
        errors = []
        for e in ANGLES:
            for nu in (.37, .56):
                phase = 3*np.pi/8
                y = .5+.46*np.cos(2*np.pi*nu*(GRID@np.array(e))+phase)
                parts = []
                for t, b in series.items():
                    if name == "truth":
                        parts.append(exact(1.2, x, e, nu, phase, t)[:2])
                    elif name in b:
                        parts.append(apply(b[name], y.reshape(37, 37)))
                if len(parts) == 3:
                    err = abs((parts[2][0]-parts[0][0])/(2*epsilon)-parts[1][1])
                    errors.extend(err.tolist())
        fd[name] = dict(count=len(errors), maximum=max(errors, default=None),
                        passed=len(errors) == 108 and max(errors) <= 1.e-6)
    return dict(frequencies=len(f), real_integral=float(gap), infinite_difference=float(tail),
                derivatives=fd, failures=failures)
