"""从固定原图条带取相互支持的三景特征，独立重算两批 2011→2013 预测。"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch_spice import inventory
from pushbroom import camera_set, CACHE, triangulate
from recompute import read_csv, write_csv, RIGHT

PAIRS = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]
TARGETS = RIGHT[2:]


def features(raw, strip, meta, reverse):
    """使用影像组相同的标称尺度与对比度门限。2013 图翻行取特征后还原到原图坐标。"""
    start, stop = int(strip["first_line"]), int(strip["stop_line"])
    path = raw / f"{strip['product']}.{start}.{stop-start}.raw"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != strip["sha256"]:
        raise ValueError(f"条带 SHA-256 不匹配 {path}")
    dn = np.frombuffer(data, dtype="<i2").reshape(stop-start, 5064)
    mask = dn >= int(meta["valid_min"])
    f = dn.astype("float32")*float(meta["scale_iof"])
    lo, median, hi = np.percentile(f[mask], [1, 50, 99])
    f[~mask] = median
    img = np.uint8(np.clip((f-lo)*(255/(hi-lo)), 0, 255))
    w = round(img.shape[1]*float(meta["cross_scan_m"])/1.30)
    h = round(img.shape[0]*float(meta["down_scan_m"])/1.05)
    resized = cv.resize(img, (w, h), interpolation=cv.INTER_AREA)
    mask = cv.resize(mask.astype("uint8"), (w, h), interpolation=cv.INTER_NEAREST)
    mask = cv.erode(mask, np.ones((25, 25), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0)
    if reverse:
        resized, mask = np.ascontiguousarray(resized[::-1]), np.ascontiguousarray(mask[::-1])
    keys, desc = cv.SIFT_create(contrastThreshold=.035).detectAndCompute(resized, mask)
    xy = np.array([k.pt for k in keys], dtype=np.float64)
    if reverse:
        xy[:, 1] = h-1-xy[:, 1]
    scale = np.array([img.shape[1]/w, img.shape[0]/h])
    xy = (xy+.5)*scale-.5
    xy[:, 1] += start
    if not (np.all((xy[:, 1] >= start) & (xy[:, 1] < stop)) and
            np.all((xy[:, 0] >= 24) & (xy[:, 0] < 5024))):
        raise ValueError("恢复的特征坐标不在科学成像区域")
    return xy, desc


def mutual(da, db):
    def ratio(a, b):
        return {m.queryIdx: m.trainIdx for m, n in cv.BFMatcher(cv.NORM_L2).knnMatch(a, b, k=2)
                if m.distance < .775*n.distance}
    ab, ba = ratio(da, db), ratio(db, da)
    return {u: v for u, v in ab.items() if ba.get(v) == u}


def raw_triangles(args):
    strips = {row["product"]: row for row in read_csv(args.imagery/"strips.csv")}
    meta = {row["product"]: row for row in read_csv(args.imagery/"manifest.csv")}
    feats = [features(args.raw, strips[p], meta[p], k >= 2) for k, p in enumerate(RIGHT)]
    stats = {"descriptors": [len(f[0]) for f in feats], "mutual": {}, "triangles": {}}
    links = {}
    for i, j in PAIRS:
        links[i, j] = mutual(feats[i][1], feats[j][1])
        stats["mutual"][f"{i}{j}"] = len(links[i, j])
        print("pair", i, j, len(links[i, j]), flush=True)
    raw = []
    for k in (2, 3):
        seen = [set(), set(), set()]
        total, used = 0, 0
        for a, b in sorted(links[0, 1].items()):
            c = links[0, k].get(a)
            if c is None or links[1, k].get(b) != c:
                continue
            total += 1
            coords = [feats[i][0][idx] for i, idx in [(0, a), (1, b), (k, c)]]
            pixels = [tuple(np.rint(coord)) for coord in coords]
            if any(pixel in previous for pixel, previous in zip(pixels, seen)):
                continue
            for pixel, previous in zip(pixels, seen):
                previous.add(pixel)
            used += 1
            raw.append(("triangle", used, k, 3, 1, coords))
        stats["triangles"][RIGHT[k]] = {"before_dedup": total, "unique": used}
    return raw, stats


def existing(our_file):
    rows = []
    for row in read_csv(our_file):
        for k in (2, 3):
            coords = [np.array([float(row[RIGHT[i]+"_"+d]) for d in ("sample", "line")])
                      for i in (0, 1, k)]
            rows.append(("four", int(row["track_id"]), k, int(row["edges"]),
                         int("01" in row["pairs"].split("|")), coords))
    return rows


def main(args):
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    cv.setRNGSeed(2026)
    args.out.mkdir(parents=True, exist_ok=True)
    inventory(args.cache)
    rows, stats = raw_triangles(args)
    rows = existing(args.imagery/"joint_tracks.csv") + rows
    ref = {(int(r["track_id"]), r["target"]): r for r in read_csv(HERE.parent/"results"/"grail_cross_year.csv")}
    output, discrepancies = [], []
    # 三维交会和目标投影均只使用 2011 两幅图的坐标，目标观测仅作单独字段保存。
    with camera_set(args.cache, "grail") as cams:
        for kind, idx, k, edges, has01, (uv, vw, obs) in rows:
            xyz, gap, angle = triangulate(cams[RIGHT[0]].ray(*uv), cams[RIGHT[1]].ray(*vw))
            target = RIGHT[k]
            prediction = np.array(cams[target].project(xyz))
            if not cams[target].inside(*prediction):
                raise ValueError("预测在目标画幅外，需单列失败数")
            if kind == "four":
                source = ref[idx, target]
                discrepancies.append(max(abs(d-float(source[col])) for d, col in zip(
                    obs-prediction, ["obs_minus_pred_s_px", "obs_minus_pred_l_px"])))
            output.append(dict(cohort=kind, track=idx, target=target, edges=edges, has01=has01,
                               sample0=uv[0], line0=uv[1], sample1=vw[0], line1=vw[1],
                               gap_m=gap, angle_deg=angle, pred_s=prediction[0], pred_l=prediction[1],
                               obs_s=obs[0], obs_l=obs[1]))
    if len(discrepancies) != 46 or max(discrepancies) > 1e-6:
        raise ValueError("原始四景轨迹或相机解发生变化")
    stats.update(views=RIGHT, opencv=cv.__version__, numpy=np.__version__,
                 max_vs_saved_delta_px=max(discrepancies))
    write_csv(args.out/"observations.csv", output)
    (args.out/"extraction.json").write_text(json.dumps(stats, indent=2)+"\n",
                                             encoding="utf-8", newline="\n")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagery", type=Path, default=HERE.parents[1]/"imagery")
    parser.add_argument("--raw", type=Path, default=CACHE.parent/"imagery")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=CACHE.parent/"registration"/"results")
    main(parser.parse_args())
