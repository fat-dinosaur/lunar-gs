"""Finite placement of independent height controls for a scalar target."""
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
from numpy.linalg import norm
from scipy.optimize import minimize, nnls


def support(points, width, e):
    """Maximize e @ x on the unit disk with pairwise strip constraints."""
    i, j = np.triu_indices(len(points), k=1)
    v = (points[i]-points[j])/width
    # Unit-normalized x. Feasible iff |v @ x| <= 1.
    if np.max(abs(v@e), initial=0.) <= 1:
        return 1., e
    v = v[norm(v, axis=1) >= 1-1e-12]
    squared = (v*v).sum(1)
    perp = v[:, [1, 0]] * np.array([1., -1.])
    offset = np.sqrt(np.maximum(0., squared-1))[:, None]*perp
    circle = np.vstack([(v+offset)/squared[:, None], (v-offset)/squared[:, None]])
    a, b = np.triu_indices(len(v), k=1)
    p, q = v[a], v[b]
    det = p[:, 0]*q[:, 1] - q[:, 0]*p[:, 1]
    ok = abs(det) > 1e-12
    pts = [circle]
    for sign in (1., -1.):
        rhs = q[ok] - sign*p[ok]
        pts.append(rhs[:, [1, 0]] * np.array([1., -1.])/det[ok, None])
    # Central symmetry supplies the other boundary intersections.
    cand = np.vstack(pts)
    feasible = (norm(cand, axis=1) <= 1+1e-11) & (np.max(abs(cand@v.T), axis=1) <= 1+1e-11)
    x = cand[feasible]
    y = x[np.argmax(abs(x@e))]
    y = y if y@e > 0 else -y
    # Nonnegative normal-cone coefficients certify a global maximum.
    normals = np.vstack([v, -v])
    active = normals[normals@y >= 1-1e-9]
    if norm(y) > 1-1e-9:
        active = np.vstack([active, y])
    _, residual = nnls(active.T, e)
    assert residual < 1e-8
    return float(y@e), y


def designs(u, g, z, ell, eps=.02, eta=.002, L=.005):
    s, e = norm(g), g/norm(g)
    D = ell @ z
    # Two disjoint candidate rings, staggered by 22.5 degrees.
    ids = tuple(range(18, 33, 2)) + tuple(range(33, 49, 2))
    assert not np.any(ell[list(ids)])
    width = 2*(eta+s*eps)/L
    noise = norm(ell, 1)*eta/s

    @lru_cache(None)
    def solved(active):
        return support(u[list(active)], width, e)

    def score(picked, lost):
        options = [(solved(active)[0], active)
                   for active in combinations(picked, len(picked)-lost)]
        worst, retained = max(options)
        return worst, retained, np.mean([p for p, _ in options])

    def radius(value):
        return noise + L*abs(D)*value

    def report(picked, bad):
        value, retained, _ = score(picked, 2*bad)
        w = L*solved(retained)[1]
        predicted = u@w
        ctrl = predicted[list(retained)]
        t = -.5*(max(ctrl)+min(ctrl))
        # Opposed height fields generate identical zero displacement data.
        h = (predicted + t + eta*np.sign(ell)) / s
        h[list(retained)] = np.clip(h[list(retained)], -eps, eps)
        pix = s*h-predicted-t
        assert max(abs(pix)) <= eta+1e-11 and norm(w) <= L+1e-12
        np.testing.assert_allclose(ell@h, radius(value), atol=1e-10, rtol=0)
        # The same recorded controls. Each explanation may corrupt a different set.
        omitted = sorted(set(picked)-set(retained))
        obs = np.zeros(len(h))
        obs[omitted[:bad]] = h[omitted[:bad]]
        obs[omitted[bad:]] = -h[omitted[bad:]]
        counts = [np.count_nonzero(abs((obs-sign*h)[list(picked)]) > eps+1e-10)
                  for sign in [1., -1.]]
        assert max(counts) <= bad
        # Independent optimization in the original three variables, including t.
        mat = np.c_[u[list(retained)]*L, np.ones(len(retained))]
        result = minimize(lambda v: -v[:2]@e, np.zeros(3), method="SLSQP",
                          constraints={"type": "ineq", "fun": lambda v:
                                       np.r_[1.-v[:2]@v[:2], eta+s*eps-abs(mat@v)]},
                          options={"ftol": 1e-12, "maxiter": 300})
        assert abs(-result.fun-value) < 1e-8
        return dict(indices=picked, arbitrary_bad=bad, worst_retained=retained,
                    radius_m=radius(value), clean_radius_m=radius(score(picked, 0)[0]),
                    delete_only_f_m=radius(score(picked, bad)[0]),
                    relative_gain_bound=L*value, witness_w=w, witness_offset_px=t,
                    witness_observed_controls_m=obs[list(picked)],
                    witness_bad_counts=counts, independent_gap_m=abs(-result.fun-value)*L*abs(D))

    rows = []
    for size, bad in [(2, 0), (3, 0), (4, 0), (4, 1), (5, 1)]:
        def key(selection):
            worst, _, avg = score(selection, 2*bad)
            return round(worst, 12), round(avg, 12), selection

        best = min(combinations(ids, size), key=key)
        rec = report(best, bad)
        rec["designs"] = comb(len(ids), size)
        rows.append(rec)
    pair = (33, 41)
    # Perpendicular control pair, and four widely spaced control points.
    transverse = (37, 45)
    cardinal = (33, 37, 41, 45)
    for a, b in combinations(ids, 2):
        direction = u[b]-u[a]
        alignment = abs(direction@e)/norm(direction)
        beta = width / norm(direction)
        closed = (1. if beta >= alignment else
                  beta*alignment + np.sqrt(max(0., (1-alignment**2)*(1-beta**2))))
        assert abs(closed-solved((a, b))[0]) < 1e-9
    return dict(candidates=ids, noise_px=eta, height_error_m=eps, gradient=L,
                unanchored_radius_m=radius(1.), noise_floor_m=noise,
                optimal=rows, east_west=report(pair, 0), north_south=report(transverse, 0),
                cardinal_one_bad=report(cardinal, 1))


def line_designs(g, D=2., eta=.002, eps=.02, L=.005, extent=42., spacing=2.):
    """Continuous placement, with a minimum footprint separation in pixels."""
    s = norm(g)
    halfwidth = eta+s*eps
    rows = []
    for k in [4, 5, 6, 7]:
        for f in [0, 1, 2]:
            r = k-2*f
            if r < 2:
                continue
            blocks, tail = divmod(k-1, r-1)
            width = (extent-tail*spacing)/blocks
            gaps = np.full(k-1, spacing)
            gaps[r-2::r-1] = width - (r-2)*spacing
            pos = np.r_[0., np.cumsum(gaps)]
            spans = [pos[idx[-1]]-pos[idx[0]] for idx in combinations(range(k), r)]
            assert abs(pos[-1]-extent) < 1e-11 and min(gaps) >= spacing-1e-12
            assert abs(min(spans)-width) < 1e-11
            radius = 2*eta/s + abs(D)*min(L, 2*halfwidth/width)
            rows.append(dict(k=k, f=f, optimal_width_px=width,
                             along_g_px=pos, radius_m=radius))
    return dict(extent_px=extent, minimum_spacing_px=spacing, rows=rows)
