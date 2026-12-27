"""R163 phase one. Geometry only. No optical inputs, masks, correlations or overlap fields."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GEO = ROOT/"04_月球数据"
PANELS = HERE.parents[1]/"replication/E033/panels"
TRACKS = ("M188670665RC", "M188684964RC")
PAIR = ("I", "R90", "R180", "R270", "M", "R90M", "R180M", "R270M")
WIDTHS = (128, 64, 32, 16)
AXES = {7: (-64, -44, -20, 0, 20, 44, 64), 6: (-54, -32, -10, 10, 32, 54)}
SPAN = {7: slice(0, 49), 6: slice(49, 85)}


def require(ok, note):
    if not ok:
        raise ValueError(note)


def cameras(local):
    require(Path.cwd() == ROOT, "run from the worktree root")
    sys.path.insert(0, str(GEO))
    sys.path.append(str(local/"pkg/Lib/site-packages"))
    import repeat_projection
    from repeat_projection._source import geometry
    # In-process path binding only. The pinned runtime checks both A-side XMLs
    # and each required kernel digest before opening the SPICE context.
    geometry.CACHE = local/"repeat_geometry"
    require(tuple(geometry.identifiers("primary", "A")) == TRACKS, "camera identity")
    cams = repeat_projection.build("primary", "A")
    require(tuple(cams) == TRACKS, "A only")
    return cams


def grids():
    with (GEO/"primary_gate/intervals.csv").open("rb", buffering=0) as f:
        data = b"".join(f.readline() for _ in range(121)).replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() ==
            "dc8d54da53dcba10daa01fea6cf21a16a8f6c2f562bce395b6da33f7dace366f", "A prefix")
    items = {(r["group"], int(r["k"])): (float(r["low_m"]), float(r["high_m"]))
             for r in csv.DictReader(data.decode("ascii").splitlines()) if r["half_m"] == "164"}
    require(len(items) == 30, "bounds")
    result = {}
    for k in range(-7, 8):
        left, right = zip(*(items[p, k] for p in TRACKS))
        a, b = max(left), min(right)
        hh = {i/2 for i in range(math.ceil(2*a), math.floor(2*b)+1)}
        h = np.array(sorted(hh | {a, b}))
        require(np.all((np.diff(h) > 0) & (np.diff(h) <= .5)), "grid")
        result[k] = h
    require(sum(map(len, result.values())) == 188813, "grid size")
    return result


def anchors(k, w):
    xx, yy = zip(*[(x, y) for n in (7, 6) for y in AXES[n] for x in AXES[n]])
    return np.array(xx)*w/128., 256*k + np.array(yy)*w/128.


def labels(k, w, grid):
    path = PANELS/f"k{k+7:02d}_w{w:03d}.json"
    a = json.loads(path.read_bytes())
    require((a["k"], a["width"], a["n"]) == (k, w, len(grid)), "panel identity")
    require(set(a["pairs"]) == set(PAIR), "D4")
    ix = {}
    for t in PAIR:
        for side in (7, 6):
            b = a["pairs"][t][str(side)]
            i = b["index"]
            require(type(i) is int and 0 <= i < len(grid) and b["label"] == grid[i], "label")
            ix[t, side] = i
    return ix


def point_support(u, v):
    # Set form, including true integer crossings only once.
    return [frozenset((row, col) for row in {math.floor(y), math.ceil(y)}
                      for col in {math.floor(x), math.ceil(x)})
            for x, y in zip(u, v, strict=True)]


class Occupancy:
    """Expanding label-independent 2-D boolean maps in native sensor coordinates."""
    def __init__(self):
        self.x, self.y, self.bits = 0, 0, None

    def fit(self, x, y):
        x0, x1 = int(x.min()), int(x.max())+2
        y0, y1 = int(y.min()), int(y.max())+2
        prev = self.bits
        if prev is not None:
            _, h, w = prev.shape
            if self.x <= x0 and self.y <= y0 and x1 <= self.x+w and y1 <= self.y+h:
                return
            x0, x1 = min(self.x, x0), max(self.x+w, x1)
            y0, y1 = min(self.y, y0), max(self.y+h, y1)
        x0, y0 = (x0//256)*256, (y0//256)*256
        new = np.zeros((2, ((y1-y0+255)//256)*256, ((x1-x0+255)//256)*256), dtype=bool)
        if prev is not None:
            dx, dy = self.x-x0, self.y-y0
            new[:, dy:dy+h, dx:dx+w] = prev
        self.bits, self.x, self.y = new, x0, y0

    def add(self, u, v):
        # Vector path uses floor plus a STRICT increment iff noninteger.
        x, y = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
        right, down = u > x, v > y
        self.fit(x, y)
        x -= self.x
        y -= self.y
        for phase, sl in SPAN.items():
            a, b = x[:, sl], y[:, sl]
            c, d = a + right[:, sl], b + down[:, sl]
            mask = self.bits[phase-6]
            mask[b, a] = mask[b, c] = mask[d, a] = mask[d, c] = True
        return int(u.size*2 - right.sum() - down.sum())

    def seen(self, phase, pos):
        row, col = pos
        return self.bits[phase-6, row-self.y, col-self.x]


def tally(points, fixed, swept):
    pixels = set().union(*points)
    u = pixels & fixed
    v = {z for z in pixels if swept(z)}
    require(u <= v, "selected support missing from sweep")
    a = sum(not b.isdisjoint(u) for b in points)
    c = sum(not b.isdisjoint(v) for b in points)
    for k, n in ((u, a), (v, c)):
        require(bool(k) == bool(n) and len(k) <= 4*n and len(pixels-k) <= 4*len(points)-n,
                "incidence bounds")
    return dict(native=len(pixels), same=len(u), scan=len(v), points=len(points),
                same_points=a, scan_points=c)


def scan(cam, pid, k, w, grid, ix, chunk):
    east, north = anchors(k, w)
    picked = {}
    occupancy = Occupancy()
    min_margin = math.inf
    integer_coords = 0
    for start in range(0, len(grid), chunk):
        h = grid[start:start+chunk, None]
        hits = cam.project(east, north, h, min_margin=64.)
        u, v = hits.sample, hits.line
        require(u.shape == (len(h), 85) and hits.valid.all() and np.isfinite(u+v).all()
                and hits.margin.min() >= 64., ("support", pid, w, k, start))
        min_margin = min(min_margin, float(hits.margin.min()))
        integer_coords += occupancy.add(u, v)
        for t in set(ix.values()):
            if start <= t < start+len(h):
                block = point_support(u[t-start], v[t-start])
                picked[t] = {s: block[sl] for s, sl in SPAN.items()}
    require(set(picked) == set(ix.values()), "selected projections")
    result = []
    for (transform, src), idx in ix.items():
        a, b = picked[idx][src], picked[idx][13-src]
        fixed = set().union(*a)
        require(all(occupancy.seen(src, z) for z in fixed), "map consistency")
        counts = tally(b, fixed, lambda z: occupancy.seen(src, z))
        result.append(dict(width=w, k=k, pair=transform, select=src, track=pid, index=idx,
                           label_m=grid[idx], selected_native=len(fixed), **counts))
    bits = occupancy.bits
    meta = dict(width=w, k=k, track=pid, labels=len(grid), start_m=grid[0], end_m=grid[-1],
                projections=85*len(grid), min_margin_px=min_margin, integers=integer_coords,
                union7=int(bits[1].sum()), union6=int(bits[0].sum()),
                common=int((bits[0] & bits[1]).sum()))
    return result, meta


def text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def summary(rows, mode="I"):
    table = []
    for w in WIDTHS:
        for phase in (7, 6):
            for pid in TRACKS:
                part = [r for r in rows if r["width"] == w and r["select"] == phase
                        and r["track"] == pid and (r["pair"] == "I") == (mode == "I")]
                require(len(part) == (15 if mode == "I" else 105), "table size")
                table.append(dict(width=w, select=phase, track=pid,
                                  **{key: sum(r[key] for r in part) for key in
                                     ("native", "same", "scan", "points", "same_points", "scan_points")}))
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", required=True, type=Path, help="authorized local/ with camera kernels")
    parser.add_argument("--chunk", type=int, default=768)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    require(1 <= args.chunk <= 2048, "chunk size")
    t0 = time.monotonic()
    h = grids()
    labels_by_window = {(k, w): labels(k, w, hh) for w in WIDTHS for k, hh in h.items()}
    print("labels checked", len(labels_by_window))
    cams = cameras(args.local.resolve())
    print("nominal cameras ready")
    rows, scans = [], []
    for (k, w), ix in labels_by_window.items():
        for pid in TRACKS:
            part, meta = scan(cams[pid], pid, k, w, h[k], ix, args.chunk)
            rows.extend(part)
            scans.append(meta)
        if k in (-7, -3, 2, 7):
            print(w, k, len(rows), round(time.monotonic()-t0, 2), "seconds")
    require(len(rows) == 1920 and len(scans) == 120, "counts")
    report = dict(physical=summary(rows), controls=summary(rows, "controls"),
                  projections=sum(r["projections"] for r in scans),
                  min_margin_px=min(r["min_margin_px"] for r in scans),
                  integer_coords=sum(r["integers"] for r in scans))
    payload = {"counts.csv": text(rows), "scans.csv": text(scans),
               "locked.json": json.dumps(report, indent=2, sort_keys=True) + "\n"}
    for name, content in payload.items():
        path = HERE/name
        if args.create:
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(content)
        require(path.read_text(encoding="utf-8") == content, name)
        print(name, hashlib.sha256(content.encode()).hexdigest())


if __name__ == "__main__":
    main()
