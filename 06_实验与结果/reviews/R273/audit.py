"""After-scoring checks. Recompute scalar counts and trace the two original passes."""
import csv
import math
from pathlib import Path

import numpy as np

import upstream as alg
from scene.generator import render

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "local" / "R273"


def verify_rows(rows):
    """No scoring functions imported. Direct scalar accounting on the common crop."""
    combined = {}
    for stress in (0, 1):
        for i in range(6):
            _, gt = render(i)
            with np.load(CACHE / f"prediction{i}_{stress}.npz") as z:
                seed = z["none"]
                maps = {key: z[key] for key in z.files if key != "input"}
            for arm in alg.ARMS:
                groups = {k: [] for k in ("all", "edge", "neither", "one", "both")}
                for y in range(4, 52):
                    for x in range(18, 86):
                        d = float(gt["disparity"][y, x])
                        p = float(maps[arm][y, x])
                        vis = gt["visible"][:, y, x]
                        blocked = maps[arm + "_T"][:, y, x] < .5
                        rec = (abs(p - d), abs(14.4 / p - 14.4 / d),
                               abs(float(seed[y, x]) - d),
                               int(sum(~vis)), int(sum(~blocked & ~vis)), int(sum(blocked & vis)))
                        groups["all"].append(rec)
                        groups[("neither", "one", "both")[sum(vis)]].append(rec)
                        if gt["edge"][y, x]:
                            groups["edge"].append(rec)
                for key, group in groups.items():
                    combined.setdefault((stress, arm, key), []).extend(group)
                    verify_one(rows[stress, str(i), arm, key], group)
    for (stress, arm, key), group in combined.items():
        verify_one(rows[stress, "pool", arm, key], group)
    assert len(rows) == 350


def verify_one(row, samples):
    def close(field, seq):
        if seq:
            assert abs(float(row[field]) - math.fsum(seq)/len(seq)) <= 5.01e-11
        else:
            assert not row[field]

    assert len(samples) == int(row["n"])
    close("mae_px", [r[0] for r in samples])
    close("mae_m", [r[1] for r in samples])
    fine = [r for r in samples if r[2] <= .5]
    close("fine_mae_px", [r[0] for r in fine])
    close("fine_mae_m", [r[1] for r in fine])
    counts = dict(fine_n=len(fine), bad=sum(r[0] > 1 for r in samples),
                  seed_bad=sum(r[2] > 1 for r in samples),
                  fixed=sum(r[0] <= 1 < r[2] for r in samples),
                  lost=sum(r[2] <= 1 < r[0] for r in samples),
                  fine_lost=sum(r[0] > .5 for r in fine), fine_bad=sum(r[0] > 1 for r in fine),
                  occluded_eyes=sum(r[3] for r in samples), missed=sum(r[4] for r in samples),
                  false_hidden=sum(r[5] for r in samples))
    counts["net"] = counts["fixed"] - counts["lost"]
    assert all(int(row[k]) == value for k, value in counts.items())


def trace(i):
    """Replay the exact choices using the image-space identity. No new estimator."""
    images, gt = render(i)
    with np.load(CACHE / f"prediction{i}_0.npz") as z:
        old, new = z["none"], z["gauss2"]
    C = alg.image_costs(images)
    U = C.mean(axis=0)
    L = alg.paths(U, images[0])
    np.testing.assert_array_equal(old, alg.D[L.argmin(-1)])
    for _ in range(2):
        modes = alg.modes_from(L, 2)
        T = np.stack([alg.transmittance(modes, alg.Camera(), s, "gauss") for s in (1, -1)])
        A = 1 - T
        revised = U + .5 * (A * (.018 - C)).sum(axis=0) + .06 * A[0] * A[1]
        L = alg.paths(revised, images[0])
    np.testing.assert_array_equal(new, alg.D[L.argmin(-1)])
    y, x = np.indices(old.shape)
    j = np.searchsorted(alg.D, old)
    k = np.searchsorted(alg.D, new)
    old_win = U[y, x, j] <= U[y, x, k]
    switched = revised[y, x, j] > revised[y, x, k]
    suppressed = ((T[:, y, x, j] < .5) & gt["visible"]).any(0)
    false_new = ((T[:, y, x, k] < .5) & gt["visible"]).any(0)
    eligible = (x >= 18) & (x < 86) & (y >= 4) & (y < 52)
    e0, e1 = abs(old - gt["disparity"]), abs(new - gt["disparity"])
    event = {"fixed": (e0 > 1) & (e1 <= 1), "fine_bad": (e0 <= .5) & (e1 > 1)}
    for tag, condition in event.items():
        for views in range(3):
            subset = eligible & condition & (gt["visible"].sum(0) == views)
            yield dict(scene=i, event=tag, views=views, n=subset.sum(),
                       nearer=(subset & (new > old)).sum(),
                       unary_reversal=(subset & old_win & switched).sum(),
                       path_needed=(subset & ~switched).sum(),
                       hidden_old=(subset & suppressed).sum(),
                       hidden_new=(subset & false_new).sum())


if __name__ == "__main__":
    with (CACHE / "scores.csv").open(encoding="utf8") as f:
        table = {(int(r["stress"]), r["scene"], r["arm"], r["area"]): r for r in csv.DictReader(f)}
    verify_rows(table)
    records = [row for i in range(6) for row in trace(i)]
    for row in records:
        key = (0, str(row["scene"]), "gauss2", ("neither", "one", "both")[row["views"]])
        assert int(table[key][row["event"]]) == row["n"]
    with (CACHE / "trace.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    if (HERE / "trace.csv").exists():
        assert (HERE / "trace.csv").read_text() == (CACHE / "trace.csv").read_text()
    print("scalar recount OK, 350 rows. Direct replay and 36 post hoc strata OK")
