"""Weighted common / independent phase tests. All scores are design gains, not observations."""
from layout import STEP, N, D5, check, lattice, orth
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import j1

ANGLES = np.arange(0., 180., .5)
BASE = (2., 4., 6., 8., 12., 16., 24., 32., 40., 64., 100., 128.)
WL = np.unique(np.r_[2.*2.**(np.arange(73)/12.), BASE, 50., 80.])
THRESH = .1
MODES = ("raw", "beam", "orbit_beam", "orbit_tilt", "joint", "orbit_phase", "site_phase", "site_free")
NAMES = ("point", "disk5", "p1d5")


def disk(wavelength):
    x = np.pi*D5/np.asarray(wavelength)
    return 2*j1(x)/x


def vectors(wavelength, angles=ANGLES):
    t = np.radians(angles)
    return (2*np.pi/wavelength)*np.stack((np.sin(t), np.cos(t)))


def operators(g, fp):
    """Orthogonal rows in the original sqrt(w) metric. Never fit against actual heights."""
    sw = np.sqrt(g.w[:, None])
    def rows(groups, a):
        values, cols, ptr = [], [], [0]
        for ix in groups:
            q = orth(sw[ix]*a[ix])
            for col in q.T:
                values.extend(col)
                cols.extend(ix)
                ptr.append(len(cols))
        return csr_matrix((values, cols, ptr), shape=(len(ptr)-1, len(sw)))
    ops = dict(beam=rows([np.arange(len(g.w))], g.channel), orbit_beam=rows(g.gt.values(), g.channel),
               orbit_tilt=rows(g.gt.values(), g.d),
               joint=rows(g.gt.values(), np.column_stack((g.channel, g.d))),
               site_free=rows(g.gs.values(), g.channel))
    for k, q in ops.items():
        s = q@q.T
        check(np.max(abs(s.diagonal()-1)) < 1.e-10 and abs(s.multiply(s).sum()-q.shape[0]) < 1.e-8,
              "orthogonality "+k)
    # RMS Lipschitz constant per cycle/m in 2D. For a change df, Jensen bounds each averaged
    # endpoint by its second moment; (a-b)^2 <= 2(a^2+b^2). Independent phase is also a contraction.
    weights = np.bincount(g.a, weights=g.w, minlength=len(g.xy))+np.bincount(g.b, weights=g.w, minlength=len(g.xy))
    cov = g.xy.T@(g.xy*weights[:, None])
    p1 = lattice.T@(lattice*(fp.T@weights)[:, None])
    lips = {k: float(2*np.pi*np.sqrt(2*np.linalg.eigvalsh(c)[-1]))
            for k, c in zip(NAMES, (cov, cov+np.eye(2)*2*D5**2/16., p1))}
    return ops, lips


def moments(x, y):
    def dot(a, b):
        return np.einsum("ij,ij->j", a, b)
    return np.array([dot(x, x), dot(y, y), dot(x, y)])


def extreme(m):
    a, b, c = m
    mid = (a+b)*.5
    spread = np.hypot((a-b)*.5, c)
    check(np.min(mid-spread) >= -1.e-10, "negative energy")
    # Column representation is [cos(b)-cos(a), sin(a)-sin(b)].
    phase = np.mod(.5*np.arctan2(2*c, a-b)+np.pi/2, np.pi)
    return np.sqrt(np.maximum(mid-spread, 0.)), np.sqrt(np.maximum(mid+spread, 0.)), np.degrees(phase)


def grouped(x, y, ids):
    # Rows must already be contiguous in this grouping.
    splits = np.r_[0, 1+np.flatnonzero(ids[1:] != ids[:-1])]
    check(len(splits) == len(np.unique(ids)), "group sorting")
    def total(u, v):
        return np.add.reduceat(u*v, splits, axis=0)
    a, b, c = total(x, x), total(y, y), total(x, y)
    lo, hi, phase = extreme((a, b, c))
    # Re-evaluate weak combinations by rotation to avoid cancellation, including all one-edge groups.
    idx = np.flatnonzero(np.any(lo <= 1.e-5*hi, axis=1))
    if len(idx):
        ends = np.r_[splits[1:], len(x)]
        for i in idx:
            t = np.radians(phase[i])
            pick = slice(splits[i], ends[i])
            lo[i] = np.linalg.norm(x[pick]*np.cos(t)+y[pick]*np.sin(t), axis=0)
    return lo, hi, ids[splits]


def gains(g, ops, x, y):
    m = moments(x, y)
    result = {"raw": extreme(m)}
    for key in ("beam", "orbit_beam", "orbit_tilt", "joint"):
        q = ops[key]
        result[key] = extreme(m-moments(q@x, q@y))
    for key, labels in (("orbit_phase", g.track), ("site_phase", g.site), ("site_free", g.site)):
        if key == "site_free":
            q = ops[key]
            u, v = x-q.T@(q@x), y-q.T@(q@y)
        else:
            u, v = x, y
        lo, hi, ids = grouped(u, v, labels)
        if key == "site_phase":
            site_low = lo[np.argsort(ids)]
        if key == "site_free":
            site_free = lo[np.argsort(ids)]
        result[key] = np.linalg.norm(lo, axis=0), np.linalg.norm(hi, axis=0), None
    return result, site_low, site_free


def weighted(g, fp, k, point):
    t = (g.xy if point else lattice)@k
    sw = np.sqrt(g.w)[:, None]
    def diff(u):
        vals = u if point else fp@u
        return (vals[g.b]-vals[g.a])*sw
    return diff(np.cos(t)), -diff(np.sin(t))


def summarize(name, kernel, mode, wl, data, lip, scale=1.):
    low, high, phi = data
    low, high = low*abs(scale), high*abs(scale)
    i, j = np.argmin(low), np.argmax(low)
    # Angle ranges from each sample to its two half-step boundaries.
    margin = 2*lip*np.sin(np.radians(.125))/wl+1.e-10
    row = dict(study=name, kernel=kernel, nuisance=mode, wavelength_m=wl, min_gain=low[i],
               weak_deg=ANGLES[i], weak_phase_deg="" if phi is None else phi[i],
               high_at_weak=high[i], rms_at_weak=np.hypot(low[i], high[i])/np.sqrt(2.),
               max_low=low[j], best_deg=ANGLES[j], max_high=np.max(high),
               weak_samples=int(np.sum(low < THRESH)), angular_uncertainty=margin,
               all_angle_lower=max(0., low[i]-margin),
               certified_strong_deg=.5*np.sum(low-margin > THRESH),
               certified_weak_all_phases_deg=.5*np.sum(high+margin < THRESH))
    return row


def run(g, fp):
    ops, lips = operators(g, fp)
    mass = np.bincount(g.site, weights=g.w)
    spectra, polar, local, zero = [], [], [], []
    for wl in WL:
        k = vectors(wl)
        for point in (True, False):
            x, y = weighted(g, fp, k, point)
            effects, by_site, by_free = gains(g, ops, x, y)
            kernels = [("point", 1.), ("disk5", disk(wl))] if point else [("p1d5", 1.)]
            for kind, scale in kernels:
                for mode, vals in effects.items():
                    spectra.append(summarize(g.name, kind, mode, wl, vals, lips[kind], scale))
            if point:
                continue
            # Independent worst direction at each window vs a single shared direction.
            raw_lo = by_site/np.sqrt(mass[:, None])
            free_lo = by_free/np.sqrt(mass[:, None])
            weak = raw_lo.min(1)
            free = free_lo.min(1)
            zero.append(dict(study=g.name, wavelength_m=wl, local_min_combined=np.linalg.norm(by_site.min(1)),
                             local_min_free_combined=np.linalg.norm(by_free.min(1)),
                             weak_sites=int(np.sum(weak < THRESH)), weak_mass=mass[weak < THRESH].sum(),
                             weak_free_sites=int(np.sum(free < THRESH)), weak_free_mass=mass[free < THRESH].sum(),
                             all_sampled_angles_above_mass=mass[weak >= THRESH].sum()))
            if wl in BASE:
                for j, theta in enumerate(ANGLES):
                    polar.append(dict(study=g.name, wavelength_m=wl, angle_deg=theta,
                                      **{m: effects[m][0][j] for m in MODES},
                                      raw_max_phase=effects["raw"][1][j],
                                      site_weak_mass=mass[raw_lo[:, j] < THRESH].sum()))
                for i, site in enumerate(g.ids):
                    local.append(dict(study=g.name, window=site, wavelength_m=wl, mass=mass[i],
                                      weak_deg=ANGLES[raw_lo[i].argmin()], conditional=weak[i],
                                      zero_filled=weak[i]*np.sqrt(mass[i]), free_conditional=free[i],
                                      free_zero_filled=free[i]*np.sqrt(mass[i]),
                                      best_low=raw_lo[i].max(), weak_samples=int(np.sum(raw_lo[i] < THRESH))))
            if wl in BASE:
                print(g.name, "P1-D5", wl, "raw / joint / free",
                      *(round(float(effects[m][0].min()), 5) for m in ("raw", "joint", "site_free")), flush=True)
    return spectra, polar, local, zero, dict(lips=lips, nuisance_ranks={k: q.shape[0] for k, q in ops.items()})
