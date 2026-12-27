"""R170. Public tables and a camera-only reconstruction of the R163 example."""
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = HERE.parents[1]
R163 = RESULTS / "reviews/R163"
sys.path.insert(0, str(R163))
HASHES = {
    "counts.csv": "fef396da2e305be210f35a8bab7477d27fa0055e042261751e32eb89c2f92822",
    "sweep.py": "15753ff4a2098ff67ad6f18a5f8c943562886b35a43c51f762daec2b5359cf1c",
    "scans.csv": "9269ab975d2ef1e5cbbc79a8fe6c18c7adf5ded662febae5a107092f4695337e",
    "trials.csv": "e17f3126b0c06bf7574b36d9cc14973d1a6a96ff4bc2afba1737a23b294fbdc6",
    "k07_w032.json": "44aa9c4fc884411c07ec7ec8f87b8b8312f0cf3b4e11858a84f1ea7a2e16a5d2",
    "forward.py": "148ce8479e54dba53adaff7b760e3647f309fa29d1946d6c04b7462e129c552f",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(data).hexdigest() == HASHES[path.name], "version drift: " + path.name)
    return data.decode("utf-8")


pinned(R163 / "sweep.py")
import sweep

TRACKS = sweep.TRACKS
WIDTHS = sweep.WIDTHS
DIRECTIONS = (7, 6)
# Inclusive native pixel centres, increasing line number downwards.
CROP = (2828, 2887, 15907, 15966)
PANEL = json.loads(pinned(RESULTS / "replication/E033/panels/k07_w032.json"))
PEAK = PANEL["pairs"]["I"]["7"]


def rows(path):
    return csv.DictReader(pinned(path).splitlines())


def tables():
    trials = {(int(r["width_m"]), int(r["k"])): r for r in rows(RESULTS / "records/E033/trials.csv")
              if r["method"] == "I"}
    records = {}
    for r in rows(R163 / "counts.csv"):
        if r["pair"] != "I":
            continue
        w, k, s, p = int(r["width"]), int(r["k"]), int(r["select"]), r["track"]
        key = (w, k, s, p)
        require(key not in records, "repeated R163 key")
        row = trials[w, k]
        prefix = f"from{s}_a{TRACKS.index(p)+1}_"
        names = {"native": "n", "same": "here_native", "scan": "any_native",
                 "same_points": "here_points", "scan_points": "any_points"}
        rec = {field: int(r[field]) for field in names}
        require(all(rec[a] == int(row[prefix+b]) for a, b in names.items())
                and float(r["label_m"]) == float(row[f"from{s}_label"])
                and int(r["points"]) == (13-s)**2 and rec["native"] == 4*(13-s)**2
                and 0 <= rec["same"] <= rec["scan"] <= rec["native"], "support mismatch")
        records[key] = rec
    require(len(trials) == 60 and len(records) == 240, "incomplete physical correspondence")
    groups = []
    for w, s, p in product(WIDTHS, DIRECTIONS, TRACKS):
        group = [records[w, k, s, p] for k in range(-7, 8)]
        totals = {field: sum(r[field] for r in group) for field in group[0]}
        groups.append(dict(width_m=w, select=s, track=p, windows_with_reuse=sum(
            r["scan"] > 0 for r in group), **totals))
    require(sum(r["same"] for r in groups) == records[16, 1, 6, TRACKS[1]]["same"] == 1
            and [sum(r["scan"] for r in groups if r["width_m"] == w) for w in WIDTHS]
            == [0, 0, 478, 4139], "unexpected aggregation")
    return groups


def pixels(xy):
    """Positive bilinear contributors. An integer coordinate uses only one index."""
    return [set(product({int(np.floor(x)), int(np.ceil(x))},
                        {int(np.floor(y)), int(np.ceil(y))})) for x, y in xy]


def reconstruct(local):
    """Only k=0, width 32, nominal cameras. No observations and no score computations."""
    pinned(ROOT / "04_月球数据/repeat_projection/forward.py")
    h = sweep.grids()[0]
    e, n = sweep.anchors(0, 32)
    t = PEAK["index"]
    require((PANEL["k"], PANEL["width"], PANEL["n"], h[t]) == (0, 32, len(h), PEAK["label"]),
            "wrong panel")
    cameras = sweep.cameras(local.resolve())
    scans = {r["track"]: r for r in rows(R163 / "scans.csv") if (r["width"], r["k"]) == ("32", "0")}
    for i, pid in enumerate(TRACKS):
        result = project(cameras[pid], e, n, h, t, scans[pid], PEAK["native"][i])
        if i == 0:
            example = result
    return example


def project(cam, e, n, h, t, meta, expected):
    hit = cam.project(e[None, :], n[None, :], h[:, None], min_margin=64.)
    xy = np.stack((hit.sample, hit.line), axis=-1)
    require(hit.valid.all() and hit.margin.min() >= 64 and np.isfinite(xy).all()
            and int(meta["projections"]) == hit.valid.size and int(meta["integers"]) == 0
            and not np.any(xy == np.floor(xy)), "unsupported geometry or integer crossing")
    # In this example every projected point has exactly four positive neighbours.
    xy0 = np.floor(xy).astype(np.int32)
    origin = xy0.min(axis=(0, 1))
    u, v = np.moveaxis(xy0-origin, 2, 0)
    seen = np.zeros((2, int(v.max())+2, int(u.max())+2), dtype=bool)
    for j, index in enumerate((slice(0, 49), slice(49, 85))):
        for du, dv in product((0, 1), repeat=2):
            seen[j, v[:, index]+dv, u[:, index]+du] = True
    require([int(a.sum()) for a in (seen[0], seen[1], seen[0] & seen[1])]
            == [int(meta[field]) for field in ("union7", "union6", "common")], "sweep mismatch")
    check_points = pixels(xy[t, 49:])
    check = set.union(*check_points)
    here = check & set.union(*pixels(xy[t, :49]))
    shared = {(x, y) for x, y in check if seen[0, y-origin[1], x-origin[0]]}
    touched = [i for i, footprint in enumerate(check_points) if footprint & shared]
    require(dict(n=len(check), here_native=len(here), any_native=len(shared),
                 here_points=sum(bool(z & here) for z in check_points), any_points=len(touched))
            == expected, "E033 check failed")
    if not shared:
        return None

    # Among reused check anchors, choose the nearest to the window centre, then
    # the smallest phase index. Earliest label with the largest shared footprint.
    q = min(touched, key=lambda i: (e[i+49]**2+n[i+49]**2, i))
    delta = np.abs(xy0[:, :49]-xy0[t, q+49])
    overlap = np.maximum(0, 2-delta).prod(axis=2)
    j, p = map(int, np.unravel_index(overlap.argmax(), overlap.shape))
    common = pixels([xy[j, p]])[0] & check_points[q]
    require(len(common) == int(overlap.max()) == 2 and common <= shared and j < t,
            "unexpected witness")
    x0, x1, y0, y1 = CROP
    require(xy0[t, :, 0].min() >= x0 and xy0[t, :, 0].max() < x1 and
            xy0[t, :, 1].min() >= y0 and xy0[t, :, 1].max() < y1, "cropped final footprints")
    # Run-length encoding of occupied cells in the displayed native rectangle.
    spans = []
    for y in range(y0, y1+1):
        row = seen[0, y-origin[1], x0-origin[0]:x1-origin[0]+1]
        edges = np.flatnonzero(np.diff(np.r_[False, row, False])) + x0
        spans.extend([y, int(a), int(b)-1] for a, b in edges.reshape(-1, 2))
    return dict(track=cam.pid, k=0, width_m=32, select=7, n=len(h), peak_index=t, peak_m=h[t],
                P_index=p, Q_index=q, example_index=j, example_m=h[j], touched=touched,
                shared_xy=sorted(shared), example_xy=sorted(common),
                peak_uv=xy[t].round(9).tolist(), crop=CROP, swept_rows_y_x0_x1=spans,
                path_h_u_v=np.column_stack((h[j:t+1], xy[j:t+1, p])).round(9).tolist())


def verify(ex):
    # Check the evidence used by the drawing, also when rendering without kernels.
    require(ex["track"] == TRACKS[0] and ex["crop"] == list(CROP)
            and ex["peak_index"] == PEAK["index"] and ex["peak_m"] == PEAK["label"]
            and ex["n"] == PANEL["n"], "example identity")
    p, q = ex["P_index"], ex["Q_index"]
    path = np.array(ex["path_h_u_v"])
    xy = np.array(ex["peak_uv"])
    require(path[0, 0] == ex["example_m"] and path[-1, 0] == ex["peak_m"]
            and np.all(np.diff(path[:, 0]) == .5) and np.array_equal(path[-1, 1:], xy[p])
            and len(path) == ex["peak_index"]-ex["example_index"]+1, "trajectory")
    fixed = set.union(*pixels(xy[:49]))
    points = pixels(xy[49:])
    check = set.union(*points)
    sweep_set = {(x, y) for y, a, b in ex["swept_rows_y_x0_x1"] for x in range(a, b+1)}
    shared = check & sweep_set
    require(len(fixed) == 196 and len(check) == 144 and not fixed & check
            and fixed <= sweep_set and len(shared) == 20 and sorted(shared) == list(map(tuple, ex["shared_xy"]))
            and [i for i, z in enumerate(points) if z & shared] == ex["touched"]
            and len(ex["touched"]) == 10 and len(ex["example_xy"]) == 2
            and pixels(path[:1, 1:])[0] & points[q] == set(map(tuple, ex["example_xy"])),
            "displayed overlap")
    require((p, q, path[0, 0], ex["peak_m"]) == (28, 22, 744.5, 808)
            and ex["example_xy"] == [[2845, 15943], [2846, 15943]], "zoom labels")
    # Independent strict-weight test on both illustrated pixels, including the negative control.
    label_positions = [path[0, 1:], xy[q+49], xy[p]]
    offsets = np.asarray(label_positions)[:, None, :] - np.asarray(ex["example_xy"])[None, :, :]
    weights = np.maximum(0, 1-np.abs(offsets)).prod(axis=-1)
    require(np.all(weights[:2] > 0) and np.all(weights[2] == 0), "bilinear weights")
