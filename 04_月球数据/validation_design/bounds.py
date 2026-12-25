"""Continuous annular bounds and finite-catalog exchange for normalized worst response."""
from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import comb

import numpy as np

if __package__:
    from .layouts import Design
else:
    from layouts import Design
from beam_observability import disk

MIN_FREQ, MAX_FREQ = 1./64., 1./12.  # cycles/metre
TRAIN_WL = (12., 16., 24., 32., 48., 64.)
CORNERS = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])


def grid_modes(wavelengths=TRAIN_WL, step_deg=2.):
    f = 1./np.asarray(wavelengths, float)
    phi = np.radians(np.arange(0., 180., step_deg))
    return (f[:, None, None]*np.column_stack((np.sin(phi), np.cos(phi)))).reshape(-1, 2)


def location(q):
    return 1./np.linalg.norm(q), np.degrees(np.arctan2(q[0], q[1])) % 180.


class Probe:
    """A pass with its own unknown phase and independent nuisance constants."""

    def __init__(self, offer):
        d = Design(offer.matrix())
        self.offer = offer
        self.points = 2.*np.pi*np.vstack((offer.a, offer.b))
        self.op = (np.eye(len(offer.a))-d.q@d.q.T)*d.sw.T
        self.rank = d.g.incidence_rank()-d.q.shape[1]
        a, b = np.linalg.norm(offer.a, axis=1), np.linalg.norm(offer.b, axis=1)
        self.L = 2.*np.pi*np.sqrt(offer.w@((a+b)**2))
        self.H = (2.*np.pi)**2*np.sqrt(offer.w@((a*a+b*b)**2))
        self.curvature = 2.*self.L**2+4.*self.H

    def amplitude(self, q):
        """Per-unit point response. The common circular kernel scales it afterwards."""
        if self.rank < 2:
            return np.zeros(len(q))
        p = q@self.points.T
        n = len(self.op)
        x, y = np.cos(p), np.sin(p)
        re = (x[:, n:]-x[:, :n])@self.op.T
        im = (y[:, n:]-y[:, :n])@self.op.T
        c = np.einsum("ij,ij->i", re, re)-np.einsum("ij,ij->i", im, im)
        s = 2.*np.einsum("ij,ij->i", re, im)
        a = .5*np.arctan2(s, c)
        v = re*np.sin(a)[:, None]-im*np.cos(a)[:, None]
        return np.sqrt(np.einsum("ij,ij->i", v, v))


def powers(probes, q, diameter=8.):
    s = np.column_stack([p.amplitude(q) for p in probes])
    kernel = disk(1./np.linalg.norm(q, axis=1), diameter)
    return (s*kernel[:, None])**2


@dataclass
class Certificate:
    lower: float
    upper: float
    witness: np.ndarray
    splits: int
    stop: str


def _evaluate(probes, centers, h):
    """Bounds on axis-parallel frequency boxes of half-width h."""
    a = np.maximum(abs(centers)-h, 0.)
    b = abs(centers)+h
    fmin = np.hypot(*a.T)
    fmax = np.hypot(*b.T)
    inside = (fmin <= MAX_FREQ+1.e-14) & (fmax >= MIN_FREQ-1.e-14)
    c = centers[inside]
    if not len(c):
        raise ArithmeticError("empty annulus at refinement")
    kernel_floor = disk(1./np.minimum(MAX_FREQ, fmax[inside]), 8.)
    corners = (c[:, None]+h*CORNERS).reshape(-1, 2)
    # Bilinear interpolation of point-kernel energies. The minimum over
    # phases is taken AFTER the common lower bound for fixed phases.
    vals = np.zeros(len(corners))
    local = np.zeros(len(c))
    for p in probes:
        vals += p.amplitude(corners)**2
        local += np.maximum(0., p.amplitude(c)-p.L*h*np.sqrt(2.))**2
    curvature = sum(p.curvature for p in probes)
    lower2 = vals.reshape(-1, 4).min(axis=1)-curvature*h*h
    lower = kernel_floor*np.sqrt(np.maximum(local, lower2)/len(probes))
    # Every witness lies in the annulus. Radial projection need not stay in
    # this particular box because the incumbent is a GLOBAL feasible value.
    norm = np.linalg.norm(c, axis=1)
    z = c*(np.clip(norm, MIN_FREQ, MAX_FREQ)/norm)[:, None]
    upper = np.sqrt(powers(probes, z).mean(axis=1))
    k = upper.argmin()
    return c, np.maximum(0., lower-1.e-10), float(upper[k]), z[k], z


def certify(probes, tolerance=.002, max_splits=120000, sampled=None):
    """Bracket the minimum over all angles, 12–64 m and common diameter in [4,8]."""
    if not probes or tolerance <= 0. or max_splits < 0:
        raise ValueError("invalid certification options")
    h = MAX_FREQ/2.
    centers = np.array([[h, -h], [h, h]])
    used, pruned, best = 0, np.inf, np.inf
    while True:
        c, lower, trial, q, feasible = _evaluate(probes, centers, h)
        if sampled is not None:
            sampled.append(feasible)
        if trial < best:
            best, witness = trial, q
        floor = min(pruned, lower.min())
        if floor > best+1.e-8:
            raise ArithmeticError("inverted annulus bound")
        uncertain = lower < best-tolerance
        if not uncertain.any() or used+uncertain.sum() > max_splits:
            return Certificate(float(max(0., min(floor, best))), float(best), witness,
                               used, "budget" if uncertain.any() else "tolerance")
        pruned = min(pruned, lower[~uncertain].min(initial=np.inf))
        used += int(uncertain.sum())
        h *= .5
        centers = (c[uncertain, None]+h*CORNERS).reshape(-1, 2)


def allocations(count, budget):
    """All unordered multisets of paid offers, with column zero the fixed base."""
    if count < 1 or budget < 0:
        raise ValueError("invalid catalog")
    idx = list(combinations_with_replacement(range(1, count+1), budget))
    costs = np.zeros((comb(count+budget-1, budget), count+1))
    costs[:, 0] = 1.
    for i, choices in enumerate(idx):
        for j in choices:
            costs[i, j] += 1.
    return idx, costs


def finite_scores(counts, power):
    """Score all finite plans in blocks, retaining one value per plan."""
    scores = np.empty(len(counts))
    for start in range(0, len(counts), 256):
        a = counts[start:start+256]
        scores[start:start+len(a)] = (a@power.T).min(axis=1)/a.sum(axis=1)
    return scores


def update_upper(scores, idx, extra):
    """Exact minimum over incoming samples. Prune only by nonnegative partial sums."""
    count = len(idx[0])+1
    if count <= 2:
        for i, row in enumerate(idx):
            scores[i] = min(scores[i], extra[:, [0, *row]].sum(axis=1).min()/count)
        return scores
    arr = np.array(idx)
    starts = np.r_[0, 1+np.flatnonzero((arr[1:, :2] != arr[:-1, :2]).any(axis=1)), len(idx)]
    # All multisets in one block share base, first and second paid offers.
    cap = count*scores.max()+1.e-14
    extra = np.ascontiguousarray(extra[extra[:, 0] <= cap].T)
    for a, b in zip(starts[:-1], starts[1:]):
        first, second = idx[a][:2]
        partial = extra[0]+extra[first]+extra[second]
        selected = np.flatnonzero(partial <= count*scores[a:b].max()+1.e-14)
        if not len(selected):
            continue
        for first_col in range(0, len(selected), 2048):
            cols = selected[first_col:first_col+2048]
            val = partial[cols][None, :]
            for j in range(2, count-1):
                val = val+extra[arr[a:b, j, None], cols]
            scores[a:b] = np.minimum(scores[a:b], val.min(axis=1)/count)
    return scores


def exchange(root, offers, budget, rounds=12, target=.005, tolerance=.002, max_splits=120000):
    """Finite-scenario optimum bounds the continuous catalog optimum from above."""
    probes = [Probe(a) for a in [root, *offers]]
    idx, counts = allocations(len(offers), budget)
    power = powers(probes, grid_modes())
    scores = finite_scores(counts, power)
    best, history, checked = None, [], set()
    for step in range(rounds):
        top = float(np.sqrt(scores.max()))
        i = int(np.flatnonzero(scores >= scores.max()-1.e-14)[0])
        trial = [probes[j] for j in (0, *idx[i])]
        sampled = []
        cert = certify(trial, tolerance, max_splits, sampled)
        if (best is None or cert.lower > best[1].lower+1.e-12
                or (abs(cert.lower-best[1].lower) <= 1.e-12 and i < best[0])):
            best = (i, cert)
        extra = powers(probes, np.vstack(sampled))
        scores = update_upper(scores, idx, extra)
        upper = float(np.sqrt(scores.max()))+1.e-10
        if upper < best[1].lower-1.e-8:
            raise ArithmeticError("exchange lower exceeds finite optimum")
        wl, theta = location(cert.witness)
        history.append(dict(step=step+1, selected=i, before=top, sampled=len(extra), lower=cert.lower,
                            witnessed=cert.upper, wavelength_m=wl, angle_deg=theta,
                            after=upper, incumbent=best[1].lower, splits=cert.splits))
        if upper-best[1].lower <= target or i in checked:
            break
        checked.add(i)
    chosen, certificate = best
    return ([probes[j].offer for j in (0, *idx[chosen])], certificate, upper, history, len(idx))
