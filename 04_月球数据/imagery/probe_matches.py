"""在真实 CDR 窄条带上初筛同名点，结果仅用于相机调试。"""
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from fetch_nac import DATA, PRIMARY, BACKUP
from nac import read_strip


def features(pid, factor, *, row_factor=1.0, flip_rows=False, contrast=0.05, erode=16):
    raw, first_line = read_strip(pid)
    valid = np.isfinite(raw)
    lo, hi = np.percentile(raw[valid], (1, 99))
    image = np.nan_to_num(raw, nan=float(np.nanmedian(raw)))
    image = np.uint8(np.clip((image - lo) * (255 / (hi - lo)), 0, 255))
    cols = round(image.shape[1] * factor)
    rows = round(image.shape[0] * row_factor)
    image = cv.resize(image, (cols, rows), interpolation=cv.INTER_AREA)
    mask = cv.resize(valid.astype("uint8"), (cols, rows), interpolation=cv.INTER_NEAREST)
    mask = cv.erode(mask, np.ones((2 * erode + 1,) * 2, np.uint8),
                    borderType=cv.BORDER_CONSTANT, borderValue=0)
    if flip_rows:
        image = np.ascontiguousarray(image[::-1])
        mask = np.ascontiguousarray(mask[::-1])
    keys, desc = cv.SIFT_create(contrastThreshold=contrast).detectAndCompute(image, mask)
    points = np.array([k.pt for k in keys], np.float64)
    if flip_rows:
        points[:, 1] = rows - 1 - points[:, 1]
    points = (points + 0.5) * [raw.shape[1] / cols, raw.shape[0] / rows] - 0.5
    points[:, 1] += first_line
    return points, desc


def ratios(desc1, desc2, threshold=0.75):
    matcher = cv.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    return {m.queryIdx: (m.trainIdx, m.distance / n.distance)
            for m, n in matcher.knnMatch(desc1, desc2, k=2) if m.distance < n.distance * threshold}


def pair(pid1, pid2, factor):
    cv.setRNGSeed(9301)
    a, da = features(pid1, factor)
    b, db = features(pid2, 1.0)
    forward = ratios(da, db)
    reverse = ratios(db, da)
    # 同一定位可以有多个 SIFT 主方向，保留较低比值的互选匹配。
    candidates = sorted((max(r, reverse[j][1]), i, j) for i, (j, r) in forward.items()
                        if j in reverse and reverse[j][0] == i)
    seen1, seen2, filtered = set(), set(), []
    for score, i, j in candidates:
        p, q = tuple(np.rint(a[i])), tuple(np.rint(b[j]))
        if p not in seen1 and q not in seen2:
            seen1.add(p)
            seen2.add(q)
            filtered.append([*a[i], *b[j], score])
    arr = np.array(filtered)
    if len(arr) < 6:
        raise ValueError(f"Too few matches for {pid1}/{pid2}")
    # 先用宽松仿射模型排除明显外点，不能用于地形精度检验。
    matrix, ransac = cv.estimateAffine2D(arr[:, :2].copy(), arr[:, 2:4].copy(), ransacReprojThreshold=5,
                                         maxIters=5000, confidence=0.999)
    residual = np.linalg.norm(arr[:, :2] @ matrix[:, :2].T + matrix[:, 2] - arr[:, 2:4], axis=1)
    keep = (ransac[:, 0] > 0) & (residual <= 5)
    data = np.column_stack([arr[keep], residual[keep]])
    if len(data) < 6:
        raise ValueError(f"Too few inliers for {pid1}/{pid2}")
    # 每个源影像 128×64 网格保留一对，供交会预检。其余同名点只存 local。
    cells = np.floor(data[:, :2] / [128, 64])
    selection = np.unique(cells, axis=0, return_index=True)[1]
    local = DATA / f"{pid1}_{pid2}.csv"
    np.savetxt(local, data, delimiter=",", fmt="%.6f",
               header="sample1,line1,sample2,line2,max_ratio,affine_residual_px", comments="")
    out = dict(view1=pid1, view2=pid2, x_resize_factor=factor,
               sift_features=[len(a), len(b)], mutual_unique=len(arr),
               affine_candidates=len(data), distributed_sample=len(selection),
               affine_median_residual_px=round(float(np.median(data[:, 5])), 4),
               extent_min_sample1_line1_sample2_line2=data[:, :4].min(axis=0).round(2).tolist(),
               extent_max_sample1_line1_sample2_line2=data[:, :4].max(axis=0).round(2).tolist())
    print(out)
    return out, [[pid1, pid2] + [f"{x:.5f}" for x in row] for row in data[selection]]


def main():
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    summary, subset = [], []
    for views, frames, scale in [(PRIMARY, "RR", 0.75), (PRIMARY, "LR", 0.75),
                                 (BACKUP, "RR", 0.81), (BACKUP, "LL", 0.81)]:
        p, q = [v + f + "C" for v, f in zip(views, frames)]
        stats, matches = pair(p, q, scale)
        summary.append(stats)
        subset.extend(matches)
    folder = Path(__file__).resolve().parent
    with (folder / "tie_points.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("view1", "view2", "sample1", "line1", "sample2", "line2",
                         "max_ratio", "affine_residual_px"))
        writer.writerows(subset)
    (folder / "match_stats.json").write_text(json.dumps(dict(opencv=cv.__version__,
        numpy=np.__version__, pairs=summary), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
