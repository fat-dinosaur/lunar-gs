"""Development-only certificate replay. No master seed or group option by design."""
import csv
import io
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "04_月球数据"), str(ROOT / "05_算法代码")]
from certified_patch import scan
from guarded_gs.inverse import box_bounds
from paired_relief import generate, witness


DEV = bytes(range(32))
GROUPS = range(4)


def check(condition, why):
    if not condition:
        raise AssertionError(why)


def projection(scene, boxes):
    loose, tight = box_bounds(scene["codes"])
    for low, high in (loose, tight):
        check(((low * 2048 <= boxes) & (boxes <= high * 2048)).all(), "box exclusion")
    sets = scan(*tight, shift_m=("1/16", "1/16"), scales=(1, 2, 4, 8), linked=True)
    z, t = scene["initial_m"], scene["truth_m"]
    check(not sets.empty and len(sets.rows) == 33, "empty outer set")
    for row, truth in zip(sets.rows, t, strict=True):
        for intervals, h in zip(row, truth, strict=True):
            check(any(l <= h * 256 <= u for l, u in intervals), "height exclusion")
    lo, hi = sets.envelope_m()
    w = np.clip(z, lo, hi)
    check(((np.minimum(z, t) <= w) & (w <= np.maximum(z, t))).all(), "overshoot")
    check(np.array_equal(abs(t-z) - abs(t-w), abs(w-z)), "damage")
    check(abs(np.diff(w, axis=1)).max() <= 0.25, "excess slope")
    if scene["level"].startswith("null_"):
        check(np.array_equal(w, z), "null update")
    return w


def report():
    out = io.StringIO()
    table = csv.writer(out, lineterminator="\n")
    table.writerow(["dev_group", "material", "n_cells", "moved", "move_fraction",
                    "initial_mae_m", "projected_mae_m", "reduction_m"])
    moved_by = {"a": 0, "b": 0}
    for g in GROUPS:
        scenes, exact = generate(DEV, g), witness(DEV, g)
        check(len(scenes) == len(exact) == 8, "missing scene")
        for i in range(0, 8, 2):
            material = scenes[i]["metadata"]["material"]
            z = np.stack([s["initial_m"] for s in scenes[i:i+2]])
            t = np.stack([s["truth_m"] for s in scenes[i:i+2]])
            w = np.stack([projection(scenes[k], exact[k]) for k in (i, i+1)])
            moved = np.count_nonzero(w != z)
            before, after = abs(z - t).sum(), abs(w - t).sum()
            check(z.size == 2178, "incorrect pair denominator")
            table.writerow([g, material, z.size, moved, moved / z.size, before / z.size,
                            after / z.size, (before - after) / z.size])
            if material in moved_by:
                moved_by[material] += moved
    check(all(moved_by.values()), "strong family has no development action")
    return out.getvalue()


if __name__ == "__main__":
    print(report(), end="")
