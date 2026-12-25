"""Public horizontal layout and strict nominal P1 disc support only."""
from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SHARED = PROJECT
if (not (PROJECT/"04_月球数据/beam_group/beams.py").is_file()
        and PROJECT.parent.name == "worktrees" and PROJECT.parent.parent.name == "local"):
    SHARED = PROJECT.parents[2]
DATA = SHARED/"04_月球数据"
sys.path.insert(0, str(DATA))
try:
    from beam_group import BeamPlan, Grid
    from laser_support.laser_kernels import stencil
finally:
    sys.path.pop(0)

N, GSD, DIAMETER = 129, 1.5, 5.
MID = N//2
FULL = np.ones((N, N), dtype=bool)
# A clipped 5 by 5 window needs at least 16 distinct neighbors.
ix = np.arange(N)
side = 1+np.minimum(ix, 2)+np.minimum(N-1-ix, 2)
IDEAL = np.outer(side, side) >= 16
FULL.flags.writeable = IDEAL.flags.writeable = False


def _rows(name):
    path = DATA/"lunokhod_sites"/(name+".csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


@lru_cache(maxsize=1)
def catalog():
    centers = {}
    points = defaultdict(dict)
    edges = defaultdict(list)
    seen = set()
    for r in _rows("centers"):
        k = r["site"]
        if k in centers:
            raise ValueError("duplicate station")
        centers[k] = (float(r["lon_e_deg"]), float(r["lat_n_deg"]),
                      int(r["frames"]), int(r["point_count"]), int(r["same_edges"]))
    for r in _rows("points"):
        k, key = r["site"], r["key"]
        if key in seen or k not in centers:
            raise ValueError("unexpected or duplicate spot")
        seen.add(key)
        points[k][key] = (int(r["record"]), int(r["spot"]),
                          float(r["lon_e_deg"]), float(r["lat_n_deg"]))
    for r in _rows("edges"):
        if r["kind"] != "same":
            continue
        k, a, b = r["site"], r["key_a"], r["key_b"]
        p, q = points[k][a], points[k][b]
        if (p[0] != q[0] or p[1] >= q[1] or int(r["delta_record"]) != 0 or
                not 20. <= float(r["distance_m"]) <= 100.):
            raise ValueError("invalid same-frame edge")
        edges[k].append((a, b, int(r["bin15"]), int(r["inv_weight"])))
    if len(centers) != 219 or len(seen) != 1266 or sum(map(len, edges.values())) != 696:
        raise ValueError("unexpected geometry inventory")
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
        source = points[k]
        grid = Grid(N, lon, lat, GSD, 1737400.)
        groups = defaultdict(list)
        for key, p in source.items():
            groups[p[0]].append(key)
        if (len(groups), len(source), len(edges[k])) != centers[k][2:]:
            raise ValueError("incomplete public layout")
        self.frames = []
        self.needed = set()
        for frame, keys in sorted(groups.items()):
            keys.sort(key=lambda key: source[key][1])
            xy = np.array([grid.to_es(*source[key][2:]) for key in keys])
            same = [e for e in edges[k] if source[e[0]][0] == frame]
            pair = [(keys.index(a), keys.index(b)) for a, b, _, _ in same]
            if not pair or len(pair) != len(set(pair)):
                raise ValueError("empty or duplicate same-frame comparisons")
            plan = BeamPlan(grid, xy, DIAMETER, pairs=pair, divisions=1, overlay=False)
            if not ((plan.baseline >= 20.) & (plan.baseline <= 100.)).all():
                raise ValueError("reprojected edge outside comparison band")
            self.frames.append((keys, same, plan))
            self.needed.update(key for a, b, _, _ in same for key in (a, b))

    def apply(self, z, mask):
        center = center_disc(z, mask)
        endpoints, differences = [], []
        for keys, edges, plan in self.frames:
            result = plan.apply(z, mask)
            for j, key in enumerate(keys):
                ok = bool(result["full"][j])
                endpoints.append(dict(key=key, full=ok, reason=str(result["reason"][j]),
                                      height_m=float(result["value_m"][j]) if ok else None))
            for j, (a, b, sector, denominator) in enumerate(edges):
                ok = bool(result["pair_ok"][j])
                differences.append(dict(key_a=a, key_b=b, bin15=sector, inv_weight=denominator,
                                        baseline_m=float(result["baseline_m"][j]), full=ok,
                                        delta_m=float(result["delta_m"][j]) if ok else None))
        ok = center is not None and all(r["full"] for r in endpoints)
        return dict(ok=ok, center_disc_m=center, endpoints=endpoints, edges=differences)


def preflight():
    """Count all public layouts before assigning any unseen image to a case."""
    centers, _, _ = catalog()
    frame_count = multi = total = covered = same = 0
    impossible = [0, 0]
    margins = [[], []]
    max_axis = 0.
    z = np.zeros((N, N))
    for lon, lat, *_ in centers.values():
        layout = Layout(lon, lat)
        frame_count += len(layout.frames)
        multi += int(len(layout.frames) > 1)
        covered += len(layout.needed)
        ok = [True, True]
        for keys, edges, plan in layout.frames:
            total += len(keys)
            same += len(edges)
            max_axis = max(max_axis, float(np.abs(plan.p).max()))
            for i, mask in enumerate((FULL, IDEAL)):
                point = plan.apply(z, mask)
                ok[i] &= point["ok"]
                margins[i].extend((point["clearance_m"]-point["required_m"]).tolist())
        for j in (0, 1):
            impossible[j] += int(not ok[j])
    return dict(stations=len(centers), multi_frame_stations=multi, frames=frame_count, beams=total,
                endpoints_of_same_frame_edges=covered, edges=same, diameter_m=DIAMETER,
                n=N, step_m=GSD, max_abs_axis_m=max_axis, full_impossible=impossible[0],
                ideal_impossible=impossible[1], full_margin_m=min(margins[0]),
                ideal_margin_m=min(margins[1]), ideal_cells=int(IDEAL.sum()))


if __name__ == "__main__":
    import json
    text = json.dumps(preflight(), indent=2, allow_nan=False)+"\n"
    path = HERE/"geometry_preflight.json"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError("geometry check changed")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print(text)
