"""Post-hoc dictionary lower bound and independent affine least-squares check."""
from pathlib import Path
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import sys
import csv
import io
import json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from camera import WIDTHS, need
from evaluate import XY, COMPARE, all_cases, difference, residual, compare
from forward import MODES, TERRAINS, truth
from inverse import IDS, FAMILIES, H, model


def check():
    design = np.column_stack((np.ones(len(XY)), XY))
    registry = all_cases()
    maxdiff = violations = 0.
    rows = []
    numeric = []
    for width in WIDTHS:
        for terrain in TERRAINS:
            target = truth(2, terrain, *XY.T*(width/2))[0]  # g=2 sets the constant to zero
            target -= target.mean()
            best = {}
            for family, ids in zip(FAMILIES, IDS):
                errors = []
                for cid in ids[::len(H)]:
                    pred = model(int(cid) + len(H)//2, XY)
                    pred -= pred.mean()
                    err = pred - target
                    errors.append(np.linalg.norm(err)/64)
                    coeff = np.linalg.lstsq(design, err, rcond=None)[0]
                    rest = err - design @ coeff
                    rem, tilt = residual(err)
                    maxdiff = max(maxdiff, float(abs(rest - rem).max()),
                                  float(abs(coeff[1:] - tilt).max()))
                best[family] = min(errors)
            for mode in MODES:
                cases = [r for r in registry if r["F"]["width"] == width and r["F"]["terrain"] == terrain
                         and r["F"]["condition"] == mode]
                need(len(cases) == 15, "stratum")
                for family, low in best.items():
                    rmse = [max(f["relative"] for f in r[family]["fits"]) for r in cases if r[family]["fits"]]
                    for r in cases:
                        for t in r[family]["fits"]:
                            violations = max(violations, float(low-t["relative"]))
                    av = np.mean(rmse) if rmse else None
                    rows.append(dict(width=width, terrain=terrain, condition=mode, family=family,
                                     denominator=len(rmse), floor_m=low, observed_m=av,
                                     above_floor_m=av-low if rmse else None,
                                     optimal_to_nm=sum(v <= low+1e-9 for v in rmse)))
                for key in COMPARE:
                    changes = [difference(r, key) for r in cases]
                    metrics = compare(changes)
                    de = [c["relative"] for c in changes if "relative" in c]
                    count = sum(d < -1e-10 for d in de)
                    stable = len(de) == 15 and np.mean(de) < -1e-10 and count >= 9
                    if metrics["terrain_pass"] != int(stable):
                        numeric.append((width, terrain, mode, key))
    need(maxdiff < 1e-10 and violations < 1e-10, "floor or detrending mismatch")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                         for k, v in r.items()})
    return out.getvalue(), dict(lstsq_max=maxdiff, possible_floor_slack_m=violations,
                                changed_terrain_gates=numeric)


if __name__ == "__main__":
    raw, notes = check()
    for name, data in (("floor.csv", raw), ("floor_check.json", json.dumps(notes, indent=2) + "\n")):
        if sys.argv[1:] == ["--record"]:
            with (HERE/name).open("x", encoding="ascii", newline="\n") as f:
                f.write(data)
        else:
            need(not sys.argv[1:] and (HERE/name).read_text("ascii") == data, "floor replay")
    print(notes)
