"""Construct a joint null example for continuous waves AND a sampled P1 chart."""
from pathlib import Path
import sys

import numpy as np

from transfer import Design, waves, wavevectors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beam_group import BeamPlan, Grid


def null_demo(g):
    sites = [g.take(g.sites == s) for s in sorted(set(g.sites))]
    ranks = np.array([x.incidence_rank() for x in sites])
    channel = np.array([Design(x).q.shape[1] for x in sites])
    local = sites[int(ranks.argmax())]
    # The independent 192 m periods contain 96 distinct samples on each axis.
    freq = np.rint(wavevectors(2.*np.pi/32., np.arange(0., 180., 5.))).astype(int)
    if (len(np.unique(np.vstack([freq, -freq]), axis=0)) != 72 or abs(freq).max() >= 48):
        raise ArithmeticError("duplicate or Nyquist mode")
    k = (2.*np.pi/192.)*freq
    wavelength = 192./np.linalg.norm(freq, axis=1)
    def components(z):
        return np.column_stack([z.real, z.imag])

    grid = Grid(97, 0., 0., 2.)
    e, s = grid.es()
    points = np.column_stack((e.ravel(), -s.ravel()))
    basis = components(np.exp(1j*(points@k.T)))
    # Preserve endpoint identity and only change N to S for E007/E008.
    keys, inv = np.unique(local.keys, return_inverse=True)
    pairs = inv.reshape(-1, 2)
    centers = np.zeros((len(keys), 2))
    centers[pairs[:, 0]] = local.a*[1., -1.]
    centers[pairs[:, 1]] = local.b*[1., -1.]
    plan = BeamPlan(grid, centers, 6., pairs=pairs, overlay=False)
    node = plan.weights@basis
    p1 = node[pairs[:, 1]]-node[pairs[:, 0]]
    exact = components(waves(local, k, 6.))
    combined = np.vstack((p1, exact))
    _, sv, vh = np.linalg.svd(combined, full_matrices=False)
    span = vh[sv > 1.e-11]
    # Deterministic projection of a fixed seed vector into the null space.
    seed = np.eye(len(freq)*2)[0]
    coeff = seed-span.T@(span@seed)
    coeff *= np.sqrt(2.)/np.linalg.norm(coeff)
    z = (basis@coeff).reshape(grid.n, grid.n)
    rms = np.sqrt(np.mean(z[:-1, :-1]**2))
    out = plan.apply(z, np.ones_like(z, bool))
    exact_error = abs(exact@coeff).max()
    p1_error = abs(out["delta_m"]).max()
    if not out["ok"] or max(abs(rms-1.), exact_error, p1_error) > 1.e-8:
        raise ArithmeticError("null example failed")
    cap = g.incidence_rank()-Design(g).q.shape[1]
    return dict(local_rank_histogram=np.bincount(ranks).tolist(),
                local_after_local_bias_histogram=np.bincount(ranks-channel).tolist(),
                dimension_per_site=len(coeff), total_modes=len(coeff)*len(sites),
                total_grid_dof=grid.n**2*len(sites), rank_upper_after_channel=cap,
                grid_null_lower=grid.n**2*len(sites)-cap, band_null_lower=len(coeff)*len(sites)-cap,
                wavelength_range_m=[float(wavelength.min()), float(wavelength.max())],
                site=str(local.sites[0]), site_rank=int(ranks.max()), site_edges=len(local.weights),
                combined_rank=len(span), coefficient_cos_then_sin=coeff.tolist(),
                sampled_rms_m=float(rms), sampled_ptp_m=float(np.ptp(z)),
                max_exact_difference_m=float(exact_error), max_p1_difference_m=float(p1_error))
