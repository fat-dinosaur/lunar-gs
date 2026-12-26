"""E022 original horizontal inventory and strict nominal/translated P1 disk estimates."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from contract import (BEAMS, COUNT, CROSS, FRAMES, KEYS, MASKS, METHODS, ROOT,
                      SAME, SIZES, TRACKS, HERE, require)

require(HERE == Path(__file__).resolve().parent, "wrong image contract")
DATA = ROOT/"04_月球数据"
sys.path.insert(0, str(DATA))
try:
    from beam_group import BeamPlan, Grid
    from laser_support.laser_kernels import center_stencil, stencil
    from beam_shift.footprints import _matrix, _variation
finally:
    sys.path.pop(0)

N, GSD, DIAMETER = 129, 1.5, 5.
MID = N//2
FULL = np.ones((N, N), dtype=bool)
AXIS = np.arange(-8, 9, dtype=float)*.75
OFFSETS = np.stack(np.meshgrid(AXIS, AXIS), axis=-1).reshape(-1, 2)
RADIUS = DIAMETER/2.
TOL = 1.e-9*max(1., np.sqrt(2.)*GSD)
EMPTY = np.zeros_like(FULL)
FULL.flags.writeable = EMPTY.flags.writeable = False


def _rows(name):
    with (DATA/"eimmart_region"/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


@lru_cache(maxsize=1)
def catalog():
    """Use the exact published order; never derive members from solver success."""
    centers, points, edges, seen, clocks = {}, defaultdict(dict), defaultdict(list), set(), set()
    expected_cross = {}
    for key, row in zip(KEYS, _rows("centers"), strict=True):
        site = row["window"]
        require(site not in centers, "duplicate window")
        centers[site] = dict(key=key, site=site, orbit=int(row["orbit"]), frames=int(row["frames"]),
                             lon_E=float(row["lon_e"]), lat_N=float(row["lat_n"]),
                             point_keys=[], same_edges=int(row["same"]))
        expected_cross[site] = int(row["cross"])
    for row in _rows("spots"):
        site, key, clock = row["window"], row["local_id"], row["clock_key"]
        orbit, rec, spot = map(int, key.split("/"))
        require(orbit == centers[site]["orbit"] and 1 <= spot <= 5 and key not in seen and
                clock not in clocks, "wrong window, reused clock or duplicate beam")
        seen.add(key)
        clocks.add(clock)
        centers[site]["point_keys"].append(key)
        points[site][key] = (rec, spot, float(row["lon_e"]), float(row["lat_n"]))
    weights, cross, pairs = defaultdict(Fraction), Counter(), set()
    for row in _rows("edges"):
        kind, site, a, b = (row[k] for k in ("kind", "window", "a", "b"))
        den, sector = int(row["weight_denominator"]), int(row["bin15"])
        p, q = points[site][a], points[site][b]
        require(p[:2] < q[:2] and (a, b) not in pairs and 20. <= float(row["distance_m"]) <= 100.
                and kind == ("same" if p[0] == q[0] else "cross") and
                0 <= sector < 12 and den > 0, "invalid horizontal edge")
        weights[kind, centers[site]["orbit"]] += Fraction(1, den)
        pairs.add((a, b))
        if kind == "same":
            edges[site].append((a, b, sector, den))
        else:
            cross[site] += 1
    orbits = {p["orbit"] for p in centers.values()}
    require(len(centers) == COUNT and len(orbits) == TRACKS and len(seen) == BEAMS and
            sum(x["frames"] for x in centers.values()) == FRAMES and
            sum(map(len, edges.values())) == SAME and sum(cross.values()) == CROSS and
            all(weights[k, o] == Fraction(1, TRACKS) for o in orbits for k in ("same", "cross")),
            "horizontal inventory or weights changed")
    for site, station in centers.items():
        frames = {r[0] for r in points[site].values()}
        require(len(frames) == station["frames"] and
                frames == {points[site][a][0] for a, *_ in edges[site]} and
                len(edges[site]) == station["same_edges"] and cross[site] == expected_cross[site],
                "incomplete frame or edge list")
    return centers, points, edges


def positions():
    return list(catalog()[0].values())


@lru_cache(maxsize=2)
def layout(site):
    centers, points, edges = catalog()
    station = centers[site]
    grid = Grid(N, station["lon_E"], station["lat_N"], GSD, 1737400.)
    source, groups = points[site], defaultdict(list)
    for key, p in source.items():
        groups[p[0]].append(key)
    frames = []
    for frame, keys in groups.items():
        xy = np.array([grid.to_es(*source[key][2:]) for key in keys])
        same = [e for e in edges[site] if source[e[0]][0] == frame]
        pair = [(keys.index(a), keys.index(b)) for a, b, _, _ in same]
        plan = BeamPlan(grid, xy, DIAMETER, pairs=pair, divisions=1, overlay=False)
        require(plan.build.all(), "nominal disk outside grid")
        frames.append((keys, same, plan))
    return frames


def center_disc(z, mask):
    # Each missing node invalidates all adjacent squares, including tangency.
    bad = np.column_stack(np.nonzero(~(mask & np.isfinite(z))))
    if len(bad):
        delta = np.maximum(np.abs(bad-MID)-1, 0)*GSD
        if np.hypot(*delta.T).min() <= RADIUS+TOL:
            return None
    rr, cc, weights, _ = stencil(RADIUS/GSD, 0., 0., False)
    return float(np.dot(z[MID+rr, MID+cc], weights))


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
    missing = [None]*len(z)
    if not mask.any():
        return [dict(clearance_m=None, point_full=False, point_m=missing, disc_full=False,
                     disc_m=missing, reason="empty") for _ in plan.p]
    data = plan.apply(z[0], mask)
    x, y = (plan.p/GSD+MID).T
    idx, weights = center_stencil(N, x, y)
    # All methods have finite height on exactly this scoring domain.
    values = np.where(mask, z, 0.).reshape(len(z), -1)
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
    require(station == catalog()[0][station["site"]], "wrong station identity")
    src = catalog()[1][station["site"]]
    z = (np.stack([maps[k] for k in METHODS]).astype(float) if maps else
         np.zeros((len(METHODS), N, N)))
    masks = {k: maps.get(k, EMPTY) for k in MASKS}
    center = {}
    for name, mask in masks.items():
        domain = z[:SIZES[name]]
        require(np.isfinite(domain[:, mask]).all(), "inconsistent finite grid support")
        center[name] = dict(n=int(mask.sum()), fraction=float(mask.mean()),
                            point_m=(domain[:, MID, MID].tolist() if mask[MID, MID]
                                     else [None]*len(domain)),
                            disc_m=[center_disc(a, mask) for a in domain])
    by_key, edges, values, valid = {}, [], {}, {}
    for keys, same, plan in layout(station["site"]):
        domains = {k: nominal(plan, z[:SIZES[k]], mask) for k, mask in masks.items()}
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
