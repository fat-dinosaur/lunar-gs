"""Fixed published station order, strict nominal values and per-beam displacement tables."""
import csv
import sys

import numpy as np

from contract import COUNT, KEYS, MASKS, METHODS, ROOT, require

# Isolated deployment has all dependencies under ROOT. Only the development worktree
# uses the shared, public geometry tree.
BASE = ROOT
if (not (ROOT/"04_月球数据/beam_group/beams.py").is_file()
        and ROOT.parent.name == "worktrees" and ROOT.parent.parent.name == "local"):
    BASE = ROOT.parents[2]
DATA = BASE/"04_月球数据"
sys.path[:0] = [str(ROOT/"05_算法代码/double_right_blind"), str(DATA)]
try:
    from nominal import DIAMETER, FULL, GSD, Layout, MID, N, catalog, center_disc
    from laser_support.laser_kernels import center_stencil
    from beam_shift.footprints import _matrix, _variation
finally:
    del sys.path[:2]

AXIS = np.arange(-8, 9, dtype=float)*.75
OFFSETS = np.stack(np.meshgrid(AXIS, AXIS), axis=-1).reshape(-1, 2)
RADIUS = DIAMETER/2.
TOL = 1.e-9*max(1., np.sqrt(2.)*GSD)
EMPTY = np.zeros_like(FULL)


def positions():
    centers, points, edges = catalog()
    rows = []
    with (DATA/"lunokhod_sites/centers.csv").open(encoding="utf-8-sig", newline="") as f:
        for key, r in zip(KEYS, csv.DictReader(f), strict=True):
            site = r["site"]
            lon, lat, n, count, same = centers[site]
            keys = r["point_keys"].split("|")
            require(len(keys) == count and set(keys) == set(points[site]), "spot keys")
            rows.append(dict(key=key, site=site, orbit=int(r["orbit"]), frames=n,
                             lon_E=lon, lat_N=lat, point_keys=keys, same_edges=same))
    require(len(rows) == COUNT and len({r["orbit"] for r in rows}) == 8 and
            sum(r["frames"] for r in rows) == 612 and
            sum(r["same_edges"] for r in rows) == sum(map(len, edges.values())) == 696,
            "station inventory")
    return rows


def box(p, radius):
    lo = (p-radius-RADIUS-TOL)/GSD+MID
    hi = (p+radius+RADIUS+TOL)/GSD+MID
    require(lo.min() > 0 and hi.max() < N-1, "layout outside preflight")
    x0, y0 = np.floor(lo).astype(int)
    x1, y1 = np.ceil(hi).astype(int)+1
    return slice(y0, y1), slice(x0, x1)


def node_validity(p, good):
    ys, xs = box(p, 6)
    if not good[ys, xs].any():
        return np.zeros((17, 17), bool)
    row, col = np.nonzero(~good[ys, xs])
    bad = (np.column_stack([col+xs.start, row+ys.start])-MID)*GSD
    if not len(bad):
        return np.ones((17, 17), bool)
    delta = np.maximum(abs(bad[None, :, :]-p-OFFSETS[:, None, :])-GSD, 0.)
    d = np.hypot(delta[..., 0], delta[..., 1]).min(axis=1)
    return (d > RADIUS+TOL).reshape(17, 17)


def pressure(p, z, mask, common):
    """Use beam_shift's P1 disk operator and residual-gradient bound before differencing."""
    valid = node_validity(p, mask)
    values = np.full((len(METHODS), 17, 17), np.nan)
    if valid.any():
        x, y = ((p+OFFSETS[valid.ravel()])/GSD+MID).T
        op = _matrix(N, x, y, RADIUS/GSD)
        values[:, valid] = (op@np.where(mask, z, 0.).reshape(len(METHODS), -1).T).T
        require(np.isfinite(values[:, valid]).all(), "nonfinite pressure table")
    require(bool(valid[8, 8]) == common["disc_full"], "nominal support disagreement")
    if valid[8, 8]:
        require(np.max(abs(values[:, 8, 8]-common["disc_m"])) <= 1.e-6, "nominal mismatch")
    result = {}
    for r in (3, 6):
        u, v = 8-int(r/.75), 9+int(r/.75)
        ys, xs = box(p, r)
        square = bool(mask[ys, xs].all())
        margin = None if common["clearance_m"] is None else common["clearance_m"]-RADIUS-r
        circle = margin is not None and margin > TOL
        interp = fp = None
        if square:
            require(circle and valid[u:v, u:v].all(), "inconsistent pressure domain")
            chunk = z[:, ys, xs]
            interp = (_variation(chunk, GSD)*min(.75/np.sqrt(2.), .75**2/(np.pi*RADIUS))).tolist()
            fp = (1.e-9*(1.+abs(chunk).max(axis=(1, 2)))).tolist()
        result[str(r)] = dict(slice=[u, v], circle_full=circle, circle_margin_m=margin,
                              box_full=square, nodes_full=int(valid[u:v, u:v].sum()),
                              interpolation_m=interp, numerical_m=fp)
    return result, values, valid


def nominal(plan, z, mask):
    missing = [None]*len(METHODS)
    if not mask.any():
        return [dict(clearance_m=None, point_full=False, point_m=missing, disc_full=False,
                     disc_m=missing, reason="empty") for _ in plan.p]
    data = plan.apply(z[0], mask)
    x, y = (plan.p/GSD+MID).T
    idx, weights = center_stencil(N, x, y)
    # All methods have finite height on exactly this scoring domain.
    values = np.where(mask, z, 0.).reshape(len(METHODS), -1)
    point = np.einsum("mbk,bk->bm", values[:, idx], weights)
    disc = plan.weights@values.T
    out = []
    for j, d in enumerate(data["clearance_m"]):
        full = bool(data["full"][j])
        out.append(dict(clearance_m=float(d), point_full=bool(d > TOL),
                        point_m=point[j].tolist() if d > TOL else missing,
                        disc_full=full, disc_m=disc[j].tolist() if full else missing,
                        reason=str(data["reason"][j])))
    return out


def summarize(station, maps):
    """Each original key has a row, including complete refusal and partial delivery."""
    layout = Layout(station["lon_E"], station["lat_N"])
    src = catalog()[1][station["site"]]
    z = (np.stack([maps[k] for k in METHODS]).astype(float) if maps else
         np.zeros((len(METHODS), N, N)))
    masks = {k: maps.get(k, EMPTY) for k in MASKS}
    center = {}
    for name, mask in masks.items():
        require(np.isfinite(z[:, mask]).all(), "inconsistent finite grid support")
        center[name] = dict(n=int(mask.sum()), fraction=float(mask.mean()),
                            point_m=z[:, MID, MID].tolist() if mask[MID, MID] else [None]*6,
                            disc_m=[center_disc(a, mask) for a in z])
    by_key, edges, values, valid = {}, [], {}, {}
    for keys, same, plan in layout.frames:
        domains = {k: nominal(plan, z, mask) for k, mask in masks.items()}
        for j, key in enumerate(keys):
            record, spot, lon, lat = src[key]
            p = plan.p[j]
            stats, values[key], valid[key] = pressure(p, z, masks["common"], domains["common"][j])
            by_key[key] = dict(key=key, record=record, spot=spot, lon_E=lon, lat_N=lat,
                               es_m=p.tolist(), pressure=stats,
                               **{k: rows[j] for k, rows in domains.items()})
        for (a, b, sector, inv), length in zip(same, plan.baseline, strict=True):
            edges.append(dict(key_a=a, key_b=b, bin15=sector, inv_weight=inv,
                              baseline_m=float(length)))
    keys = station["point_keys"]
    require(set(keys) == set(by_key) and len(edges) == station["same_edges"], "omitted key")
    table = dict(key=np.asarray(keys), axis_m=AXIS, disc_m=np.stack([values[k] for k in keys]),
                 full=np.stack([valid[k] for k in keys]))
    return dict(center=center, spots=[by_key[k] for k in keys], same_edges=edges), table
