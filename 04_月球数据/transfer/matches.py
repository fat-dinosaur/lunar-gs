"""CPU-only four-view feature screening. No terrain input or camera optimization."""
import itertools
from collections import defaultdict
import cv2 as cv
import numpy as np

from data import DATA, VIEWS, read_csv, require


def strip(pid):
    path, = DATA.glob(pid+".*.raw")
    _, first, height, _ = path.name.split(".")
    item, = [r for r in read_csv("downloads.csv") if r["name"] == path.name]
    require(item["url"].endswith("/"+pid+".IMG") and
            int(item["first_byte"]) == 5064 + int(first)*10128 and
            int(item["bytes"]) == int(height)*10128 and
            int(item["source_bytes"]) == 5064 + 52224*10128, pid)
    dn = np.fromfile(path, "<i2").reshape(int(height), 5064)
    return int(first), dn


def detect(dn, ok):
    lo, hi = np.percentile(dn[ok], (1, 99))
    gray = np.clip((dn.astype(np.float32)-lo)*255/(hi-lo), 0, 255).astype("uint8")
    gray = cv.resize(gray, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
    mask = cv.erode(ok[::2, ::2].astype("uint8"), np.ones((25, 25), "uint8"),
                    borderType=cv.BORDER_CONSTANT, borderValue=0)
    keys, desc = cv.SIFT_create(nfeatures=8000, contrastThreshold=.025).detectAndCompute(gray, mask)
    xy = (np.array([p.pt for p in keys])+.5)*2-.5
    return xy, desc


def features(pid, reverse):
    first, dn = strip(pid)
    # Opposite line order in 2010. Sample increases westward in all four scenes.
    if reverse:
        dn = dn[::-1]
    xy, desc = detect(dn, dn >= -32752)
    if reverse:
        xy[:, 1] = dn.shape[0]-1-xy[:, 1]
    xy[:, 1] += first
    return xy, desc


def ratio(a, b):
    match = cv.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=96))
    return {m.queryIdx: (m.trainIdx, m.distance/n.distance)
            for m, n in match.knnMatch(a, b, k=2) if m.distance < .75*n.distance}


def pairs(desc, i, j, names=VIEWS):
    a, x = desc[i]
    b, y = desc[j]
    f, g = ratio(x, y), ratio(y, x)
    candidates = [(u, v, max(t, g[v][1])) for u, (v, t) in f.items() if v in g and g[v][0] == u]
    require(len(candidates) >= 6, "Too few mutual matches")
    src = np.array([a[u] for u, _, _ in candidates])
    dst = np.array([b[v] for _, v, _ in candidates])
    # A single affine model is only a texture screen. It favors low relief.
    model, inliers = cv.estimateAffine2D(src, dst, ransacReprojThreshold=8., maxIters=10000, confidence=.999)
    require(model is not None and inliers is not None, "No affine consensus")
    error = np.linalg.norm(src @ model[:, :2].T + model[:, 2]-dst, axis=1)
    hits = [(u, v, t, d) for (u, v, t), d, good in zip(candidates, error, inliers[:, 0]) if good and d <= 8.]
    return sorted(hits, key=lambda h: h[2]), dict(pair=f"{i}{j}", view1=names[i], view2=names[j],
                                                  mutual=len(candidates), affine_kept=len(hits))


def run_matching():
    cv.ocl.setUseOpenCL(False)
    cv.setNumThreads(1)
    cv.setRNGSeed(1206)
    desc = [features(pid, i >= 2) for i, pid in enumerate(VIEWS)]
    edges, summary, ties = defaultdict(set), [], []
    for i, j in itertools.combinations(range(4), 2):
        hits, row = pairs(desc, i, j)
        cells = set()
        for u, v, t, d in hits:
            edges[i, u].add((j, v))
            edges[j, v].add((i, u))
            (x, y), (s, l) = desc[i][0][u], desc[j][0][v]
            cell = (int(x//160), int(y//160))
            if (i, j) in ((0, 1), (2, 3)) and cell not in cells:
                cells.add(cell)
                ties.append(dict(view1=VIEWS[i], view2=VIEWS[j], sample1=round(x, 5), line1=round(y, 5),
                                 sample2=round(s, 5), line2=round(l, 5), max_ratio=round(t, 5),
                                 affine_residual_px=round(d, 5)))
        row["sampled"] = len(cells)
        summary.append(row)
        print(row, flush=True)
    seen, tracks = set(), []
    for node in edges:
        if node in seen:
            continue
        stack, group = [node], set()
        while stack:
            v = stack.pop()
            if v not in group:
                group.add(v)
                stack.extend(edges[v]-group)
        seen.update(group)
        if sorted(i for i, u in group) != [0, 1, 2, 3] or min(len(edges[v]) for v in group) < 2:
            continue
        support = sorted(f"{i}{j}" for i, u in group for j, v in edges[i, u] if i < j)
        pts = [desc[i][0][u] for i, u in sorted(group)]
        tracks.append((support, pts))
    unique = [set() for _ in VIEWS]
    rows = []
    for support, pts in sorted(tracks, key=lambda rec: -len(rec[0])):
        if any(tuple(np.rint(xy)) in prev for prev, xy in zip(unique, pts)):
            continue
        rec = dict(track_id=len(rows)+1, edges=len(support), pairs="|".join(support))
        for p, xy, prev in zip(VIEWS, pts, unique):
            prev.add(tuple(np.rint(xy)))
            rec[p+"_sample"], rec[p+"_line"] = (round(v, 5) for v in xy)
        rows.append(rec)
    print("Four views", len(rows), "complete", sum(r["edges"]==6 for r in rows))
    return ties, rows, summary


if __name__ == "__main__":
    ties, rows, summary = run_matching()
    print(rows[:2])
