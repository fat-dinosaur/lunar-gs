"""Continuous sinusoidal probes of a fixed same-frame difference geometry."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import j1, jn_zeros

TAU = .10
ZERO = 1.e-10
ANGLES = np.arange(0., 180., .5)
DETAIL = (2., 4., 6., 8., 12., 16., 24., 32., 40., 64., 100., 128.)
WAVELENGTHS = np.unique(np.r_[2.*2.**(np.arange(73)/12.), DETAIL, 50., 80.])
DIAMETERS = (0., 4., 6., 8.)


def wavevectors(wavelength_m, angle_deg):
    """Shape [modes, 2]. Angle of propagation from north towards east."""
    wl, angle = np.broadcast_arrays(wavelength_m, angle_deg)
    if not np.isfinite(wl).all() or not np.isfinite(angle).all() or (wl <= 0.).any():
        raise ValueError("positive wavelengths and finite directions required")
    theta = np.radians(angle.ravel())
    return (2.*np.pi/wl.ravel()[:, None])*np.column_stack([np.sin(theta), np.cos(theta)])


def disk(wavelength_m, diameter_m):
    """Signed Fourier transform of a unit-mass uniform disk, or point at D=0."""
    wl, d = np.broadcast_arrays(wavelength_m, diameter_m)
    if (wl <= 0.).any() or (d < 0.).any() or not np.isfinite(wl+d).all():
        raise ValueError("invalid wavelength or footprint diameter")
    u = np.pi*d/wl
    return np.divide(2.*j1(u), u, out=np.ones_like(u), where=u != 0.)


def waves(layout, k, diameter_m=0.):
    """Complex edge response [edge,mode]. Scalar D or [edge,2] per endpoint."""
    k, d = np.asarray(k, float), np.asarray(diameter_m, float)
    wl = 2.*np.pi/np.linalg.norm(k, axis=1)
    if d.ndim == 0:
        mid = .5*(layout.a+layout.b)@k.T
        half = .5*(layout.b-layout.a)@k.T
        return (2j*disk(wl, d))*np.exp(1j*mid)*np.sin(half)
    if d.shape != (len(layout.a), 2):
        raise ValueError("diameter_m must be scalar or [edge,2]")
    return (disk(wl, d[:, 1:2])*np.exp(1j*(layout.b@k.T))
            -disk(wl, d[:, :1])*np.exp(1j*(layout.a@k.T)))


def basis(c):
    """Orthonormal basis for the weighted nuisance column space, no reference channel."""
    u, s, _ = np.linalg.svd(c, full_matrices=False)
    return u[:, s > s.max(initial=0.)*max(c.shape)*np.finfo(float).eps]


def project(z, q):
    return z-q@(q.T@z)


def phase(z):
    """Exact common-phase extrema and RMS of a weighted complex column."""
    c2 = np.einsum("ik,ik->k", z, z)
    angle = np.mod(.5*(np.pi-np.angle(c2)), np.pi)
    part = z*np.exp(1j*angle)
    lo = np.linalg.norm(part.real, axis=0)
    hi = np.linalg.norm(part.imag, axis=0)
    return lo, hi, np.hypot(lo, hi)/np.sqrt(2.), angle


class Design:
    def __init__(self, layout):
        self.g = layout
        self.sw = np.sqrt(layout.w)[:, None]
        self.c = self.sw*layout.incidence()
        self.q = basis(self.c)

    def gains(self, k, diameter_m=0.):
        z = self.sw*waves(self.g, k, diameter_m)
        raw_lo, raw_hi, raw_rms, _ = phase(z)
        lo, hi, rms, phi = phase(project(z, self.q))
        return dict(lo=lo, hi=hi, rms=rms, phase_rad=phi,
                    raw_lo=raw_lo, raw_hi=raw_hi, raw_rms=raw_rms,
                    cap=np.sqrt(2.)*raw_rms)

    def groups(self, keys):
        return [(rows, basis(self.c[rows])) for key in np.unique(keys)
                for rows in [np.flatnonzero(keys == key)]]


def _by_group(z, parts):
    info = []
    for rows, q in parts:
        block = z[rows]
        info.append((phase(block), phase(project(block, q))))
    return np.asarray(info).transpose(1, 2, 0, 3)  # raw/relaxed, statistic, group, mode


def _attained(z, q, parts, angles):
    shifted = np.empty_like(z.real)
    for a, (rows, _) in zip(angles, parts):
        shifted[rows] = (z[rows]*np.exp(1j*a)).real
    return np.linalg.norm(project(shifted, q), axis=0)


def free_phases(design, z, parts):
    """Bracket a common-channel minimum when phases vary independently by group."""
    raw, relaxed = _by_group(z, parts)
    lower = np.linalg.norm(relaxed[0], axis=0)
    upper = np.minimum.reduce([phase(project(z, design.q))[0],
                               _attained(z, design.q, parts, raw[3]),
                               _attained(z, design.q, parts, relaxed[3])])
    return lower, upper


def _best_grid(stat, alpha, nphase):
    """Optimize local phases for each sampled common phase. Period pi for group energy."""
    low, high, _, optimal = stat
    common = np.arange(nphase)[:, None, None]*np.pi/nphase
    delta = (optimal[None]-common+np.pi/2.) % np.pi-np.pi/2.
    angles = common+np.clip(delta, -alpha, alpha)
    dist = angles-optimal
    energy = np.sum((low*np.cos(dist))**2+(high*np.sin(dist))**2, axis=1)
    idx = np.argmin(energy, axis=0)
    cols = np.arange(len(idx))
    return np.sqrt(energy[idx, cols]), angles[idx, :, cols].T


def bounded_drift(design, k, diameter_m, shift_m=2., nphase=180):
    """Minimize over common phase and independent radius-limited translations per track.

    A lower bound lets channel constants vary by track. Each upper witness
    is evaluated after only one global channel projection.
    """
    if shift_m < 0. or not np.isfinite(shift_m) or nphase < 1:
        raise ValueError("invalid drift or phase grid")
    z = design.sw*waves(design.g, k, diameter_m)
    parts = design.groups(design.g.tracks)
    alpha = np.linalg.norm(k, axis=1)*shift_m
    nominal = phase(project(z, design.q))[0]
    raw, relaxed = _by_group(z, parts)
    grid_min, angles = _best_grid(relaxed, alpha, nphase)
    _, raw_angles = _best_grid(raw, alpha, nphase)
    cap = np.linalg.norm(z, axis=0)
    # Any common phase is within pi/(2*nphase) of a grid value modulo pi.
    margin = 2.*np.sin(np.pi/(4.*nphase))*cap
    lower = np.maximum.reduce([np.linalg.norm(relaxed[0], axis=0), grid_min-margin,
                               nominal-2.*np.sin(.5*np.minimum(np.pi, alpha))*cap])
    upper = np.minimum.reduce([nominal, _attained(z, design.q, parts, angles),
                               _attained(z, design.q, parts, raw_angles)])
    return lower, upper


def disk_bands(diameter_m, threshold=TAU, low=2., high=128.):
    """All intervals in [low,high] where 2*abs(K)<=threshold, continuous wavelength."""
    if not (0. < threshold < 2. and 0. < low < high and diameter_m > 0.):
        raise ValueError("invalid disk band")
    scale = np.pi*diameter_m
    a, b = scale/high, scale/low
    n = int(b/np.pi)+3
    zeros = jn_zeros(1, n)
    extrema = jn_zeros(2, n)
    points = np.sort(np.r_[a, zeros[(zeros > a) & (zeros < b)],
                           extrema[(extrema > a) & (extrema < b)], b])

    def f(u):
        return 4.*abs(j1(u))/u-threshold

    cuts = [a, b]
    for x, y in zip(points[:-1], points[1:]):
        if f(x)*f(y) < 0.:
            cuts.append(brentq(f, x, y))
    cuts.sort()
    intervals = [(scale/y, scale/x) for x, y in zip(cuts[:-1], cuts[1:]) if f(.5*(x+y)) <= 0.]
    return sorted(intervals), sorted(scale/zeros[(zeros >= a) & (zeros <= b)])


def _merge(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and merged[-1][1] == a:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def angular_bands(g, wavelength_m, diameter_m, threshold=TAU, resolution_deg=1./128):
    """Certify weak sectors for any phases by bounding the unprojected edge cap."""
    if resolution_deg <= 0.:
        raise ValueError("angular resolution must be positive")
    d = g.b-g.a
    factor = 2.*abs(float(disk(wavelength_m, diameter_m)))
    if factor <= threshold:
        return [[0., 180.]], []
    slope = factor*np.pi/wavelength_m*np.sqrt(g.w@np.sum(d*d, axis=1))
    yes, uncertain = [], []
    left = np.arange(180., dtype=float)
    step = 1.
    while len(left):
        mid = left+.5*step
        k = .5*wavevectors(wavelength_m, mid)
        cap = factor*np.sqrt(g.w@np.sin(d@k.T)**2)
        margin = slope*np.radians(step/2.)+1.e-12
        certain = cap+margin <= threshold
        yes.extend((a, a+step) for a in left[certain])
        borderline = left[(cap-margin <= threshold) & ~certain]
        if step <= resolution_deg:
            uncertain.extend((a, a+step) for a in borderline)
            break
        step *= .5
        left = np.r_[borderline, borderline+step]
    return _merge(yes), _merge(uncertain)
