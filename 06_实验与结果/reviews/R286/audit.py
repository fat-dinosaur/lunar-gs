"""Post-score audit of fixed predictions, no feedback to the estimator."""
import csv
import json
import math

import numpy as np

from bench import examples
from predict import CACHE, HERE, signature, key
from solver import Camera, solve, ARMS


def count(row, points):
    d0 = [p[0] for p in points]
    d1 = [p[1] for p in points]
    fine = [p for p in points if p[0] <= .5]
    measures = {"n": len(points), "bad": sum(e > 1 for e in d1),
                "changed": sum(p[3] != 0 for p in points),
                "nearer": sum(p[3] > 0 for p in points),
                "lost": sum(a <= 1 < b for a, b in zip(d0, d1, strict=True)),
                "fixed": sum(b <= 1 < a for a, b in zip(d0, d1, strict=True)),
                "fine_n": len(fine), "fine_lost": sum(p[1] > .5 for p in fine),
                "fine_bad": sum(p[1] > 1 for p in fine)}
    assert all(int(row[k]) == v for k, v in measures.items())
    for mask, px, z in ((points, "mae_px", "mae_m"), (fine, "fine_px", "fine_m")):
        if mask:
            for j, col in ((1, px), (2, z)):
                assert abs(math.fsum(p[j] for p in mask) / len(mask) - float(row[col])) < 5.01e-11
        else:
            assert not row[px] and not row[z]


def inspect(folder):
    with (HERE / f"{folder}_scores.csv").open(encoding="utf8") as f:
        groups = {(row["scene"], row["area"], row["arm"]): row for row in csv.DictReader(f)}
    seals = json.loads((HERE / f"{folder}_seal.json").read_text())
    combined, attribution = {}, []
    for i, image, param, truth in reversed(list(examples(folder))):
        k = key(image, param)
        with np.load(CACHE / folder / "out" / f"{k}.npz") as file:
            data = dict(file)
        assert signature(data) == seals.pop(k)
        # Independent formula for the projected Gaussian features, same public optics
        # for every example. This tests calibration independence in pixel coordinates.
        result = solve(image, Camera(), analytic=True)
        assert np.array_equal(result.disparity, data["witness"])
        assert np.array_equal(result.support_eye, data["eye"])
        for arm in ARMS:
            by = {category: [] for category in ("all", "edge", "both", "one", "neither")}
            for y in range(4, 52):
                for x in range(18, 86):
                    t = float(truth["disparity"][y, x])
                    v = sum(truth["visible"][:, y, x])
                    h, q = float(data["none"][y, x]), float(data[arm][y, x])
                    z = float(param[0]*param[1])
                    p = (abs(h-t), abs(q-t), abs(z/q-z/t), q-h)
                    by["all"].append(p)
                    by[("neither", "one", "both")[v]].append(p)
                    if truth["edge"][y, x]:
                        by["edge"].append(p)
            for cat, points in by.items():
                count(groups.pop((str(i), cat, arm)), points)
                combined.setdefault((cat, arm), []).extend(points)
        crop = np.s_[4:52, 18:86]
        true = truth["disparity"][crop]
        seed, free, main, panel, box = [data[a][crop] for a in ("none", "free", "witness", "panel", "box2")]
        assert np.array_equal(main, np.minimum(seed, free))
        bad, after = abs(seed-true) > 1, abs(free-true) > 1
        denied = free > seed
        near = seed-true > 1
        far = true-seed > 1
        assert np.all((abs(main-true) > 1)[far])
        vis = truth["visible"][:, 4:52, 18:86]
        one = vis.sum(0) == 1
        eye = data["eye"][crop]
        selected = (eye != 0) & one
        right_eye = np.where(eye > 0, vis[0], vis[1])
        record = dict(seed_too_near=near.sum(), seed_too_far=far.sum(),
                      veto=denied.sum(), forfeited=(denied & bad & ~after).sum(),
                      protected=(denied & ~bad & after).sum(),
                      protected_fine=(denied & (abs(seed-true) <= .5) & after).sum(),
                      changed_one=selected.sum(), matches_visible=(selected & right_eye).sum(),
                      differs_panel=(panel != main).sum(), differs_box=(box != main).sum(),
                      delta_bad_box=int((abs(main-true) > 1).sum()) - int((abs(box-true) > 1).sum()))
        attribution.append(dict(dataset=folder, scene=i, **record))
    for (cat, arm), points in combined.items():
        count(groups.pop(("pool", cat, arm)), points)
    assert not groups and not seals
    stats = {k: sum(r[k] for r in attribution) for k in record}
    print(folder, stats)
    return attribution[::-1] + [dict(dataset=folder, scene="pool", **stats)]


if __name__ == "__main__":
    rows = inspect("trial") + inspect("fresh")
    with (CACHE / "audit.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if (HERE / "audit.csv").exists():
        assert (HERE / "audit.csv").read_text() == (CACHE / "audit.csv").read_text()
    print("560 rows verified. Analytic replay on 14 stacks identical.")
