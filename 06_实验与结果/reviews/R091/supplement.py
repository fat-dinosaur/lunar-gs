"""Exploratory R091 checks prompted by the registered diagnostic results."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from review import (ALT, CAPS, CONFIG, EPS, METHODS, MODES, P, T, blend, bounded_split, check, data_for,
                    expectation, np, run, table, trend)


def graph_rank(pairs):
    """Incidence rank = dimension of differences realizable by free endpoints."""
    root = {}

    def find(a):
        root.setdefault(a, a)
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    r = 0
    for a, b in pairs:
        x, y = find(a), find(b)
        if x != y:
            root[x] = y
            r += 1
    return r


def structure(x, mode):
    b = x.modes[mode]
    ok = np.flatnonzero(b.ok)
    win, w, z = x.win[ok], x.w[ok], b.v[ok]
    fit, _ = trend(win, x.es[ok], w, z)
    useful = np.zeros(len(ok), dtype=bool)
    for station in np.unique(win):
        i = win == station
        h = graph_rank([x.pairs[k] for k in ok[i]])
        s = np.linalg.svd(x.es[ok[i]]*np.sqrt(w[i, None]), compute_uv=False)
        rank = int(np.count_nonzero(s > 1.e-12*s[0]))
        check(h >= rank, "closure rank")
        useful[i] = h > rank
    if not useful.all():
        check(np.max(np.abs((z-fit)[~useful])) < 1.e-7, "unexpected closure error")
    check(useful.any(), "no trend contrast")
    q = w[useful]/w[useful].sum()
    for j in ALT:
        d = z[:, j]-z[:, T]
        r = ((z-fit)[:, j]-(z-fit)[:, T])[useful]
        contrast = expectation(q, d[useful]**2)
        check(contrast > EPS, "zero contrast")
        k = np.minimum(np.abs(d), 5.)
        observed = b.sums["cap5"]
        gain = (observed[:, j]-observed[:, T]).sum()
        lo, hi = bounded_split(gain, expectation(w[useful], k[useful]), expectation(w[~useful], k[~useful]))
        yield dict(site=x.site, readout=mode, method=METHODS[j], free_windows=int(len(np.unique(win[useful]))),
                   free_edges=int(useful.sum()), free_fraction=w[useful].sum()/b.p, free_gap_m2=contrast,
                   free_remainder_share=expectation(q, r*r)/contrast,
                   free_gain5_lo_m=lo, free_gain5_hi_m=hi)


def shared(x):
    """Only between identical masks. Keep denominators; no imputation on unmatched edges."""
    d, p = x.modes["disc"], x.modes["point"]
    if not np.array_equal(d.ok, p.ok):
        return
    w = d.weight[d.ok]
    k = d.v[d.ok]-p.v[p.ok]
    t = d.v[d.ok, T]
    for j in ALT+[T]:
        # One further fixed step along the point -> D5 change, not another convolution.
        dist = expectation(w, k[:, j]**2)/d.p
        dm = (p.sums["mse"][:, j]-d.sums["mse"][:, j]).sum()/d.p
        extrapolation = blend(dm, dist, -1.)
        a = t-d.v[d.ok, j]
        gap = expectation(w, a*a)/d.p
        along = expectation(w, a*k[:, j])/d.p
        cosine = None if min(gap, dist) < EPS else along/np.sqrt(gap*dist)
        if j == P:
            check(max(abs(dm), dist) < EPS, "plane is not invariant")
        for c in CAPS:
            left, right = p.sums["cap"+str(c)], d.sums["cap"+str(c)]
            drop = (left[:, j]-right[:, j]).sum()
            mixed = right[:, j]-left[:, T]
            check(abs(drop) <= expectation(w, np.minimum(c, np.abs(k[:, j])))+EPS, "kernel bound")
            leave = (mixed.sum()-mixed)*len(x.tracks)/(len(x.tracks)-1)
            yield dict(site=x.site, method=METHODS[j], cap_m=c, point_minus_disc_m=drop,
                       disc_j_minus_point_t_m=mixed.sum(), mixed_drop_min_m=leave.min(), mixed_drop_max_m=leave.max(),
                       point_minus_disc_m2=dm, step_m2=dist, extra_step_m2=extrapolation, cosine_to_t=cosine)


def compute():
    geometry, kernel = [], []
    for site in CONFIG:
        x = data_for(site)
        for mode in MODES:
            geometry.extend(structure(x, mode))
        kernel.extend(shared(x))
    return {"structure.csv": table(geometry), "kernel.csv": table(kernel)}


if __name__ == "__main__":
    run(compute)
