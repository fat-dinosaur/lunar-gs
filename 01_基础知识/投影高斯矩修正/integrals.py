"""Fixed ground-domain quadrature of the original PT01 perspective model."""
from math import exp
import numpy as np

from moments import T0, A, Q0, VARIANTS


def nodes(center, sigma, n):
    # Domain endpoints remain fixed. Panel boundaries depend on t0 only.
    cuts = [-1., 1.]
    for s in (0, 1, 2, 4, 6, 9, 13, 18, 26):
        for sign in (-1, 1):
            x = center+sign*s*sigma
            if -1 < x < 1:
                cuts.append(x)
    left = np.array(sorted(set(cuts)))
    half = .5*np.diff(left)
    x, weights = np.polynomial.legendre.leggauss(n)
    return ((left[:-1]+half)[:, None]+half[:, None]*x).ravel(), (half[:, None]*weights).ravel()


def perspective(sigma, n=18, step=1.e-18):
    """One complex step. No derivative of the quadrature nodes or of the pixel."""
    a, b = map(float, A)
    u, v = map(float, Q0)
    t0 = float(T0)
    t = t0+1j*step
    g0 = 1+t0*(a*u+b*v)
    x, wx = nodes(u/g0, sigma, n)
    y, wy = nodes(v/g0, sigma, n)
    x = x[None, :]
    y = y[:, None]
    area = wy[:, None]*wx[None, :]
    g = 1+t*(a*u+b*v)
    physical = .5+(u/g-v/g+u*v/g**2)/8
    residual = .5+(x-y+x*y)/8-physical
    depth = 1-t*(a*x+b*y)
    px, py = x/depth, y/depth
    j11, j12 = (1-t*b*y)/depth**2, t*b*x/depth**2
    j21, j22 = t*a*y/depth**2, (1-t*a*x)/depth**2
    det = j11*j22-j12*j21
    # det>0 throughout the real test domain; use this analytic branch.
    measure = area*depth**(-3)/(2*np.pi*sigma**2*det)
    bx = t*(a*j11+b*j12)/depth
    by = t*(a*j21+b*j22)/depth
    out = {}
    for name, (gamma, power) in VARIANTS.items():
        dx = px+sigma**2*gamma*bx-u
        dy = py+sigma**2*gamma*by-v
        zx = (j22*dx-j12*dy)/det
        zy = (-j21*dx+j11*dy)/det
        # Bilinear extension, no complex conjugation. Subtract target before
        # quadrature to reduce cancellation at small sigma.
        w = measure*depth**power*np.exp(-.5*(zx*zx+zy*zy)/sigma**2)
        val = np.sum(w*residual)/np.sum(w)
        out[name] = np.array([val.real, val.imag/step])
    return out


def lattice(ratio, phase, span=64):
    idx = np.arange(-span, span+1, dtype=float)+phase
    weights = np.exp(-.5*(idx*ratio)**2)
    weights /= weights.sum()
    mean_h = float(weights@idx)
    dt = -ratio**2*float(weights@((idx-mean_h)**2))
    return mean_h, dt


def sampling():
    r = exp(-8.)
    worst = 32*r*(1+r)/(1-r)**3
    lower = .25-exp(-4.)/(1-exp(-4.))**2
    if worst >= .011 or lower <= .2:
        raise ArithmeticError("analytic tail bounds invalid")
    result = {}
    for ratio in (4., 2., 1., .5):
        for phase in (0., .25):
            mean, dt = lattice(ratio, phase)
            alt = lattice(ratio, phase, 96)
            np.testing.assert_allclose([mean, dt], alt, atol=1e-14, rtol=0)
            if ratio == 4. and ((phase == 0 and abs(dt) > worst)
                                or (phase == .25 and mean < lower)):
                raise ArithmeticError("lattice witness failed")
            result[f"{ratio:g},{phase:g}"] = dict(value_over_h=round(mean, 13),
                                                 derivative=round(dt, 13))
    return result
