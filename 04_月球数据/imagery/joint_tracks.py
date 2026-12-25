"""独立于 SPICE 的 4 视图纹理对应，输入仅为条带和名义采样间距。"""
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from fetch_nac import DATA, PRIMARY, BACKUP
from probe_matches import features, ratios

OUT = Path(__file__).resolve().parent
VIEWS = [name + "RC" for name in PRIMARY + BACKUP]


def links(desc, i, j):
    a, da = desc[i]
    b, db = desc[j]
    forward, reverse = ratios(da, db, 0.775), ratios(db, da, 0.775)
    mutual = [(u, v) for u, (v, _) in forward.items() if v in reverse and reverse[v][0] == u]
    if len(mutual) < 6:
        raise ValueError(f"Too few features in pair {i}, {j}")
    x = np.array([a[u] for u, v in mutual])
    y = np.array([b[v] for u, v in mutual])
    affine, mask = cv.estimateAffine2D(x, y, ransacReprojThreshold=4, confidence=0.999, maxIters=5000)
    residual = np.linalg.norm(x @ affine[:, :2].T + affine[:, 2] - y, axis=1)
    keep = (mask[:, 0] > 0) & (residual <= 4)
    edges = [((i, u), (j, v)) for (u, v), passed in zip(mutual, keep) if passed]
    np.savetxt(DATA / f"joint_{VIEWS[i]}_{VIEWS[j]}.csv", np.column_stack([x, y, residual])[keep],
               delimiter=",", header="sample1,line1,sample2,line2,affine_residual_px", comments="",
               fmt="%.6f")
    return edges, dict(view1=VIEWS[i], view2=VIEWS[j], mutual=len(mutual), accepted=len(edges))


def components(edges):
    graph = defaultdict(set)
    for a, b in edges:
        graph[a].add(b)
        graph[b].add(a)
    seen = set()
    for seed in graph:
        if seed in seen:
            continue
        seen.add(seed)
        todo, group = [seed], {seed}
        while todo:
            for nxt in graph[todo.pop()] - seen:
                seen.add(nxt)
                group.add(nxt)
                todo.append(nxt)
        # 每景恰好一个特征点，每点至少有两条匹配边。排除多义和单边接入。
        if sorted(i for i, _ in group) == [0, 1, 2, 3] and min(len(graph[u]) for u in group) >= 2:
            links = sorted(f"{a[0]}{b[0]}" for a in group for b in graph[a] if a < b)
            yield sorted(group), links


def main():
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    cv.setRNGSeed(2026)
    with (OUT / "manifest.csv").open(encoding="utf-8") as inp:
        web = {r["product"]: r for r in csv.DictReader(inp)}
    # 用共同的名义间距统一纹理尺度。匹配坐标在拟合前就已还原到各自的 CDR。
    desc = [features(pid, float(web[pid]["cross_scan_m"]) / 1.30,
                     row_factor=float(web[pid]["down_scan_m"]) / 1.05,
                     flip_rows=pid[:-2] in BACKUP, contrast=0.035, erode=12)
            for pid in VIEWS]
    edges, pairs = [], []
    for i, j in itertools.combinations(range(4), 2):
        subset, summary = links(desc, i, j)
        edges.extend(subset)
        pairs.append(summary)
    # 对同位置不同方向的 SIFT 特征优先保留支持边更多的分量。
    seen = [set() for _ in VIEWS]
    rows = []
    for nodes, support in sorted(components(edges), key=lambda item: (-len(item[1]), item[0])):
        pts = np.array([desc[i][0][k] for i, k in nodes])
        pixels = [tuple(np.rint(xy)) for xy in pts]
        if any(p in previous for p, previous in zip(pixels, seen)):
            continue
        for p, previous in zip(pixels, seen):
            previous.add(p)
        rows.append([len(rows) + 1, len(support), "|".join(support), *(f"{v:.5f}" for v in pts.ravel())])
    with (OUT / "joint_tracks.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["track_id", "edges", "pairs", *(pid + "_" + axis for pid in VIEWS
                                                         for axis in ("sample", "line"))])
        writer.writerows(rows)
    stats = dict(views=VIEWS, opencv=cv.__version__, numpy=np.__version__, pairs=pairs,
                 tracks=len(rows), complete_graphs=sum(row[1] == 6 for row in rows))
    print(stats)
    (OUT / "joint_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
