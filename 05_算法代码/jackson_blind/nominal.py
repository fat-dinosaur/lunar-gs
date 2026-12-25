"""E014 水平几何。只用 next_region 的同帧边，端点以原地理坐标映射到格网。"""
from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DATA = PROJECT/"04_月球数据"
REGION = DATA/"next_region"
sys.path.insert(0, str(DATA))
try:
    from beam_group import BeamPlan, Grid
    from laser_support.laser_kernels import stencil
finally:
    sys.path.pop(0)

N, GSD, DIAMETER = 129, 1.5, 5.
MID = N//2
FULL = np.ones((N, N), dtype=bool)
FULL.flags.writeable = False
COUNTS = (16, 436, 1015, 3148, 4202)


def _rows(name):
    with (REGION/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def parse_layout(windows, spots, links):
    centers, frames, clocks, seen = {}, {}, set(), set()
    points, edges = defaultdict(dict), defaultdict(list)
    for r in windows:
        k = r["window"]
        orbit, start, n = (int(r[t]) for t in ("orbit", "first_seq", "frames"))
        if k != f"{orbit}-{start}-{n}" or k in centers or not 1 <= n <= 3:
            raise ValueError("invalid window")
        centers[k] = (float(r["lon_e"]), float(r["lat_n"]), int(r["same"]))
        frames[k] = {(orbit, f) for f in range(start, start+n)}
    clock_map, local_map = {}, {}
    for r in spots:
        k, key, clock = r["window"], r["local_id"], r["clock_key"]
        orbit, seq, s = map(int, key.split("/"))
        co, met, tick, slot = map(int, clock.split("/"))
        frame, stamp = (orbit, seq), (co, met, tick)
        if (frame not in frames[k] or (co, slot) != (orbit, s) or key in seen or clock in clocks
                or clock_map.setdefault(frame, stamp) != stamp
                or local_map.setdefault(stamp, frame) != frame):
            raise ValueError("inconsistent local or clock key")
        seen.add(key)
        clocks.add(clock)
        points[k][key] = (seq, s, float(r["lon_e"]), float(r["lat_n"]), clock)
    pairs = set()
    for r in links:
        if r["kind"] == "cross":
            continue
        k, a, b = r["window"], r["a"], r["b"]
        p, q = points[k][a], points[k][b]
        sector, den = int(r["bin15"]), int(r["weight_denominator"])
        if (r["kind"] != "same" or p[0] != q[0] or p[1] >= q[1] or (a, b) in pairs
                or not 0 <= sector < 12 or den <= 0 or not 20 <= float(r["distance_m"]) <= 100):
            raise ValueError("invalid same-frame edge")
        pairs.add((a, b))
        edges[k].append((a, b, sector, den))
    for k, group in frames.items():
        active = {tuple(map(int, a.split("/")[:2])) for a, _, _, _ in edges[k]}
        if active != group or len(edges[k]) != centers[k][2]:
            raise ValueError("incomplete frame or edge set")
    counts = (len({o for o, _ in clock_map}), len(centers), len(clock_map), len(seen), len(pairs))
    return centers, points, edges, counts


@lru_cache(maxsize=1)
def catalog():
    centers, points, edges, counts = parse_layout(_rows("centers"), _rows("spots"), _rows("edges"))
    if counts != COUNTS:
        raise ValueError("unexpected JACKSONPK01 inventory")
    return centers, points, edges


def center_disc(z, mask):
    # A missing node invalidates every adjacent bilinear square, also at tangency.
    bad = np.column_stack(np.nonzero(~(mask & np.isfinite(z))))
    if len(bad):
        delta = np.maximum(np.abs(bad-MID)-1, 0)*GSD
        if np.hypot(*delta.T).min() <= DIAMETER/2.+1.e-8:
            return None
    rr, cc, weights, _ = stencil(DIAMETER/(2.*GSD), 0., 0., False)
    return float(np.dot(z[MID+rr, MID+cc], weights))


class Layout:
    """One station. One BeamPlan per actual emission, with no observed values."""
    def __init__(self, lon, lat):
        centers, points, edges = catalog()
        found = [k for k, xy in centers.items() if abs(lon-xy[0]) <= 1.e-9
                 and abs(lat-xy[1]) <= 1.e-9]
        if len(found) != 1:
            raise ValueError("unknown or ambiguous public center")
        k, = found
        self.window = k
        source = points[k]
        grid = Grid(N, lon, lat, GSD, 1737400.)
        # Only endpoints of the predeclared same-frame edges determine support.
        self.needed = {v for a, b, _, _ in edges[k] for v in (a, b)}
        self.clocks = {key: source[key][4] for key in self.needed}
        groups = defaultdict(list)
        for key in self.needed:
            groups[source[key][0]].append(key)
        self.frames = []
        for frame, keys in sorted(groups.items()):
            keys.sort(key=lambda key: source[key][1])
            xy = np.array([grid.to_es(*source[key][2:4]) for key in keys])
            same = [e for e in edges[k] if source[e[0]][0] == frame]
            pair = [(keys.index(a), keys.index(b)) for a, b, _, _ in same]
            if not pair or len(pair) != len(set(pair)):
                raise ValueError("empty or duplicate same-frame comparisons")
            plan = BeamPlan(grid, xy, DIAMETER, pairs=pair, divisions=1, overlay=False)
            self.frames.append((keys, same, plan))

    def apply(self, z, mask):
        center = center_disc(z, mask)
        endpoints, differences = [], []
        for keys, edges, plan in self.frames:
            result = plan.apply(z, mask)
            for j, key in enumerate(keys):
                ok = bool(result["full"][j])
                endpoints.append(dict(key=key, clock_key=self.clocks[key], full=ok,
                                      reason=str(result["reason"][j]),
                                      height_m=float(result["value_m"][j]) if ok else None))
            for j, (a, b, sector, denominator) in enumerate(edges):
                ok = bool(result["pair_ok"][j])
                differences.append(dict(key_a=a, key_b=b, bin15=sector, weight_denominator=denominator,
                                        baseline_m=float(result["baseline_m"][j]), full=ok,
                                        delta_m=float(result["delta_m"][j]) if ok else None))
        ok = center is not None and bool(differences) and all(r["full"] for r in endpoints)
        return dict(ok=ok, center_disc_m=center, endpoints=endpoints, edges=differences)
