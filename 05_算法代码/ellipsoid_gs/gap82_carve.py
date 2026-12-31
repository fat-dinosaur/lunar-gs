"""R398, held-out test: free right bins vs continuous occlusion witnesses.

This module creates single-row priors only when the candidate is occluded.
Neither the thickness nor the covered surface is claimed to be measured.
"""
import numpy as np

if __package__:
    from . import gap82 as core
else:
    import gap82 as core


def _pack(pair, d, radius):
    """Same construction for all compared decisions, differing only by support."""
    g = core._flat_gradient(d)
    a = np.broadcast_to(radius**2*np.eye(2), (d.size, 2, 2))
    band = core._band(a, g.reshape(-1, 2)).reshape(d.shape)
    return dict(state=core.lift(pair, d, g, np.full_like(g, radius), band), d=d)


def _table(pair, first, claimed):
    v, u = np.nonzero(claimed)
    disparity = first[v, u]
    x = np.rint(u-disparity).astype(int)
    valid = x >= 0
    cells = np.full_like(first, -np.inf)
    np.maximum.at(cells, (v[valid], x[valid]), disparity[valid])
    return cells


def _proposals(pair, claimed, first):
    """Nearest certified left continuation and a bracketing 1-D line."""
    h, w = first.shape
    x = np.broadcast_to(np.arange(w), (h, w))
    L = np.maximum.accumulate(np.where(claimed, x, -1), axis=1)
    R = np.minimum.accumulate(np.where(claimed, x, w)[:, ::-1], axis=1)[:, ::-1]
    v = np.arange(h)[:, None]
    dl, dr = first[v, np.maximum(L, 0)], first[v, np.minimum(R, w-1)]
    blend = dl+(dr-dl)*(x-L)/np.maximum(1, R-L)
    line = np.where(R < w, blend, dl)
    slope = np.zeros_like(first)
    for y, end in zip(*np.nonzero(claimed)):
        start = end
        while (start > 0 and end-start < 7 and claimed[y, start-1]
               and abs(first[y, start]-first[y, start-1]) <= 1.):
            start -= 1
        if start < end:
            axis = np.arange(start, end+1)-(end+start)*.5
            slope[y, end] = axis @ first[y, start:end+1]/(axis @ axis)
    onward = np.clip(dl+slope[v, np.maximum(L, 0)]*(x-L), 2., 18.)
    return L, R, dl, dr, line, onward


def _free_match(pair, cells, rejected):
    """Step-one matching on the same class of local footprints as the first test."""
    h, w = cells.shape
    y, x = np.nonzero(rejected)
    trial = x[:, None]-np.arange(2, 19)
    owner = cells[y[:, None], np.maximum(0, trial)]
    free = (trial >= 0) & ~np.isfinite(owner)
    can_view = np.zeros_like(rejected)
    can_view[y, x] = free.any(axis=1)
    center = (y >= 4) & (x >= 4) & (y < h-4) & (x < w-4) & free.any(axis=1)
    y, x = y[center], x[center]
    result = np.full_like(cells, np.nan)
    if not len(x):
        return result, can_view
    # Call the same estimator at every residue class of the stride-two grid.
    probe = _unit_patches(pair, y, x)
    costs, orient = core._volumes(pair, probe)
    np.copyto(costs, -2., where=~free[center, None, :])
    disp, shape, orientation, score = core._peaks((costs, orient))
    col = np.rint(x-disp[:, 0]).astype(int)
    check = np.clip(col, 0, w-1)
    reverse = core._reciprocal(pair.left, pair.right)[y, check]
    ok = ((score[:, 0] >= .72) & (score[:, 0]-score[:, 1] >= .12)
          & (col >= 0) & ~np.isfinite(cells[y, check])
          & (reverse > 0) & (abs(reverse-disp[:, 0]) <= 1.))
    ids = np.flatnonzero(ok)
    if len(ids):
        pixel = y[ids]*w+col[ids]
        rank = np.lexsort((x[ids], -score[ids, 0], pixel))
        hit = ids[rank[np.r_[True, np.diff(pixel[rank]) != 0]]]
        result[y[hit], x[hit]] = disp[hit, 0]
    return result, can_view


def _unit_patches(pair, y, x):
    p = np.arange(-4, 5)
    ox, oy = (a.ravel() for a in np.meshgrid(p, p))
    gy, gx = np.gradient(pair.left)
    average = lambda a: core.nd.uniform_filter(a, 3)[y, x]
    ang = .5*np.arctan2(2*average(gx*gy), average(gx*gx-gy*gy))
    n = np.c_[np.cos(ang), np.sin(ang)]
    normal = n @ np.stack([ox, oy])
    along = n @ np.stack([oy, -ox])
    iso = np.broadcast_to(np.exp(-.5*(ox*ox+oy*oy)/2.2**2), normal.shape)
    weights = np.stack([iso]+[np.exp(-.5*((normal-t)**2+(along/3)**2))
                              for t in (0., 1., -1.)], axis=1)
    return None, y, x, n, y[:, None]+oy, x[:, None]+ox, ox, oy, weights


def _intersection(cells, y, x, prior):
    """Nearest point of the union of actual clipped occluded segments."""
    # d in [2,18], right integer r; a cell owns [r-.5,r+.5) (ties to even).
    offsets = np.arange(2., 19.)
    right = x[:, None]-offsets.astype(int)
    owner = cells[y[:, None], np.maximum(right, 0)]
    lo = np.maximum(2., offsets-.5+1e-9)
    hi = np.minimum(np.minimum(18., offsets+.5-1e-9), owner-.5-1e-9)
    hi = np.minimum(hi, x[:, None])
    value = np.clip(prior[:, None], lo, hi)
    feasible = (right >= 0) & (hi >= lo)
    gaps = np.where(feasible, abs(value-prior[:, None]), np.inf)
    nearest = np.argmin(gaps, axis=1)
    return np.where(feasible.any(axis=1), value[np.arange(len(y)), nearest], np.nan)


def _across(first, claimed, target, prior, kind):
    """Does a *right-hand* foreground group own the projected background?

    Test the projected opacity at a continuous right coordinate. This is an
    occlusion proxy. It does not show that the extrapolated range is true.
    """
    result = np.zeros_like(claimed)
    slopes = core._flat_gradient(first)
    for y in np.flatnonzero(target.any(axis=1)):
        x = np.flatnonzero(target[y])
        yp, xp = np.nonzero(claimed[max(0, y-1):y+2])
        yp += max(0, y-1)
        d = first[yp, xp]
        if not len(d):
            continue
        delta = y-yp
        g = slopes[yp, xp]
        pad = .55**2
        if kind == "matrix":
            a = np.broadcast_to(pad*np.eye(2), (len(d), 2, 2))
            width = core._band(a, g)
            warp = np.broadcast_to(np.eye(2), a.shape).copy()
            warp[:, 0] -= g
            c = warp @ a @ warp.transpose(0, 2, 1)
            c[:, 0, 0] += width**2
            shift = c[:, 0, 1]/c[:, 1, 1]
            sigma = np.linalg.det(c)/c[:, 1, 1]
        else:
            shift = -g[:, 1]
            sigma = pad*((1-g[:, 0])/(1. if kind == "plane" else .995))**2
        trial = prior[y, x, None]
        offset = x[:, None]-trial-(xp-d+shift*delta)
        q = offset**2/sigma + delta**2/pad
        active = (q <= 9.) & (xp > x[:, None]) & (d > trial+.5)
        trans = np.prod(1-.96*np.exp(-.5*q)*active, axis=1)
        result[y, x] = (trans <= .5) & (x >= trial[:, 0])
    return result


def proposals(pair, matcher):
    pair.validate()
    v, x = np.indices(pair.left.shape)
    def solve(old):
        return matcher(pair.left, pair.right, old, pair.f, pair.B, pair.cx, pair.cy)
    first, valid, _ = solve(pair.old)
    raw, valid_raw, _ = solve(np.full_like(first, np.nan))
    claimed = (x >= first) & np.where(pair.known, valid_raw & (abs(raw-first) <= 1.), valid)
    rejected = ~pair.known & ~claimed
    cells = _table(pair, first, claimed)
    fresh, free = _free_match(pair, cells, rejected)
    L, R, dl, dr, line, prior = _proposals(pair, claimed, first)
    y0, x0 = np.nonzero(rejected & ~free & (L >= 0))
    restricted = np.full_like(first, np.nan)
    restricted[y0, x0] = _intersection(cells, y0, x0, prior[y0, x0])
    take_a, take_b = np.isfinite(fresh), np.isfinite(restricted)
    on_a = np.where(take_a, fresh, first)
    on_b = np.where(take_b, restricted, on_a)
    assert not np.any(take_a & take_b)
    flip = (rejected & (L >= 0) & (R < first.shape[1]) & (dr > dl+.5)
            & (R-dr <= L-dl+1))
    both = _across(first, claimed, flip, prior, "matrix")
    screen = _across(first, claimed, flip, prior, "screen")
    plane = _across(first, claimed, flip, prior, "plane")
    right = np.maximum(0, np.rint(x-prior).astype(int))
    rounded = flip & (x >= prior) & (cells[v, right] > prior+.5)
    estimates = dict(classic=first, branch_a=on_a, carve=on_b,
                     b_zero=np.where(take_b, dl, on_a),
                     b_linear=np.where(take_b, line, on_a),
                     b_open=np.where(take_b, prior, on_a),
                     bridge=np.where(both, prior, first),
                     bridge_zero=np.where(both, dl, first),
                     bridge_linear=np.where(both, line, first),
                     bridge_round=np.where(rounded, prior, first),
                     bridge_screen=np.where(screen, prior, first),
                     bridge_plane=np.where(plane, prior, first))
    return estimates, dict(free=free, take_a=take_a, take_b=take_b, flip=flip, bridge=both,
                           certified=claimed, rejected=rejected, integer=rounded)


def reconstruct(pair, matcher):
    """Protected and wide versions share choices. Never discard the method tag."""
    estimates, routes = proposals(pair, matcher)
    states = {k: _pack(pair, d, .285) for k, d in estimates.items()}
    states["wide"] = _pack(pair, estimates["carve"], .55)
    return states, routes
