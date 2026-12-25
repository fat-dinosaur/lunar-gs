"""Analytic and Monte Carlo comparisons with known synthetic covariance only."""
from math import erfc, sqrt

import numpy as np
from numpy.linalg import norm, solve

from geometry import orth
from score import design, support


def cdf_error(snr):
    return .5*erfc(snr/(2*sqrt(2.)))


def experiment(passes, seed=2602, repeats=20000):
    s = np.concatenate([p.north for p in passes])
    group = np.repeat(np.arange(3), [len(p.north) for p in passes])
    blocks = group[:, None] == group
    U = np.column_stack([col for i in range(3) for col in (group == i, (group == i)*s)])
    C, weights = [], []
    for j, p in enumerate(passes):
        D = design(p)[0]
        v = np.zeros((len(D), len(s)))
        v[:, group == j] = D
        C.append(v)
        weights.extend([1/(3*len(v))]*len(v))
    C = np.vstack(C)
    assert np.linalg.matrix_rank(C) == len(C)
    weights = np.array(weights)
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((repeats, len(s)))
    results = {}
    # Each pass has unit marginal variance. rho is a shared along-north field.
    for rho in (0., .6):
        cov = np.exp(-abs(s[:, None]-s[None, :])/6.)*(rho+(1-rho)*blocks)
        L = np.linalg.cholesky(cov)
        P = orth(solve(L, U))
        G = C@cov@C.T
        trials = Z@L.T
        out = {}
        for wavelength in (5., 12., 30., 60.):
            d = np.sin(2*np.pi*s/wavelength)
            # A=0, B=d. Under A, the observed paired gap is m - h^T epsilon.
            v = C@d
            h = 2*C.T@(weights*v)
            m = weights@v**2
            sd = sqrt(h@cov@h)
            iid = norm(h)
            naive = norm(2*weights*v*np.sqrt(np.diag(G)))
            # Replay from raw per-point correlated errors -> overlapping squared losses.
            residual = trials@C.T
            paired = ((residual-v)**2-residual**2)@weights
            replay = np.std(paired, ddof=1)
            assert abs(replay/sd-1.) < .05
            np.testing.assert_allclose(paired, m-trials@h, atol=2e-13)
            # Gaussian simple-v-simple testing with arbitrary per-pass affine terms.
            best = norm(P@solve(L, d))
            best_chord = sqrt(v@solve(G, v))
            direct = 2*m/sd
            assert best+1e-10 >= best_chord and best_chord+1e-10 >= direct
            h_opt = solve(L.T, P.T@(P@solve(L, d)))
            np.testing.assert_allclose(h_opt@U, 0., atol=1e-10)
            np.testing.assert_allclose(h_opt@cov@h_opt, best**2, atol=1e-10)
            np.testing.assert_allclose(h_opt@d, best**2, atol=1e-10)
            # For an unknown |f''|<=kappa, h supports separation until this threshold.
            radius = sum(support(p.north, h[group == j]) for j, p in enumerate(passes))
            out[str(int(wavelength))] = dict(
                expectation_m2=m, analytical_sd_m2=sd, replay_sd_m2=replay,
                replay_mean_m2=np.mean(paired), iid_raw_sd_m2=iid,
                diagonal_chords_sd_m2=naive, sd_over_iid=sd/iid, sd_over_diagonal=sd/naive,
                separation_full=best, separation_chord_space=best_chord, separation_score=direct,
                gaussian_minimax_error_full=cdf_error(best), gaussian_error_score=cdf_error(direct),
                kappa_separable_below=m/radius,
                kappa_overlap_above=.5*(2*np.pi/wavelength)**2)
        results[str(rho)] = out
    assert results["0.0"]["5"]["sd_over_iid"] < 1. < results["0.0"]["30"]["sd_over_iid"]
    return dict(covariance="exp(-|dN|/6) * [rho + (1-rho)*same_pass] m²", repeats=repeats,
                seed=seed, by_shared_fraction=results)
