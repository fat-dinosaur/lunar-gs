"""After-the-fact flat-scene verification. Analytic separability, direct geometric queries."""
from pathlib import Path
import sys
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from itertools import product
import csv
import json
import numpy as np
from camera import ORIGIN, SUN, VIEW
from forward import packet


def full_frames(case, order):
    # For a plane z=-1, each harmonic factors into one column and one row phasor.
    waves, noise = packet(0)
    t = VIEW[:, :2]/VIEW[:, 2, None]
    de, dn = t[0] - t[1]
    nodes, weights = np.polynomial.legendre.leggauss(order)
    pix = np.arange(256)[:, None] + .5*nodes
    weights *= .5
    frames = []
    for v in range(2):
        east = .625*(ORIGIN[v, 0] - pix) - t[v, 0]
        obs = .625*(pix - ORIGIN[v, 1])

        def drift(y):
            if not v or case in ("base", "weak"):
                return y*0.
            if case == "shift":
                return y*0. + 1.5
            if case == "shear":
                return .5 + y/32.
            if case == "bend":
                return 1.8*np.cos(.24 + y*np.pi/64)
            raise ValueError(case)

        lo, hi = obs-1., obs+1.
        for _ in range(55):
            mid = .5*(lo + hi)
            ge = mid + dn*drift(mid) >= obs
            lo, hi = np.where(ge, lo, mid), np.where(ge, mid, hi)
        y = .5*(lo + hi)
        north, extra_east = y - t[v, 1], -de*drift(y)
        signal = np.zeros((256, 256))
        for xfreq, yfreq, phase in waves:
            k = xfreq*(.06 if case == "weak" else 1.)
            h = np.exp(1j*(k*east + phase)) @ weights
            g = np.exp(1j*(k*extra_east + yfreq*north)) @ weights
            signal += np.outer(g, h).imag
        weak = case == "weak"
        material = .46 + (.035 if weak else .20)*signal/12
        law = SUN[v, 2]
        if weak:
            law /= SUN[v, 2] + VIEW[v, 2]
        frames.append(material*law*[1., .93][v] + .00065*noise[v].reshape(256, 256))
    return frames


def dictionaries():
    grid = [0, -2, 2, -4, 4]
    all_shapes = []
    for a, b, d in product(grid, repeat=3):
        if d:
            all_shapes += [(a, b, d, "G"), (a, b, d, "P")]
        else:
            all_shapes.append((a, b, d, "T"))
    return all_shapes


def project_direct(images, width, side, combos):
    axis = np.array([-64, -44, -20, 0, 20, 44, 64] if side == 7 else [-54, -32, -10, 10, 32, 54])/64.
    x, y = (g.ravel() for g in np.meshgrid(axis, axis))
    s = x**2 + y**2
    radial = {"G": np.exp(-2*s), "P": np.where(s < 1, (1-s)**2, 0.), "T": 0.}
    delta = np.stack([np.round((a*x + b*y + d*radial[f])/.125)*.125 for a, b, d, f in combos])
    z = (delta[:, None] + np.arange(-10., 10.25, .5)[None, :, None]).reshape(-1, len(x))
    curves = []
    for chunk in np.array_split(z, 12):
        unit, ok = [], np.ones(len(chunk), dtype=bool)
        for v, frame in enumerate(images):
            u = ORIGIN[v, 0] - (x*width/2 - chunk*VIEW[v, 0]/VIEW[v, 2])/.625
            w = ORIGIN[v, 1] + (y*width/2 - chunk*VIEW[v, 1]/VIEW[v, 2])/.625
            j, i = u.astype(int), w.astype(int)
            alpha, beta = u-j, w-i
            top = frame[i, j] + alpha*(frame[i, j+1] - frame[i, j])
            bottom = frame[i+1, j] + alpha*(frame[i+1, j+1] - frame[i+1, j])
            f = top + beta*(bottom-top)
            ok &= f.std(axis=1) >= .003
            unit.append((f - f.mean(axis=1, keepdims=True))/f.std(axis=1, keepdims=True))
        curves.append(np.where(ok, (unit[0]*unit[1]).mean(axis=1), np.nan))
    return np.concatenate(curves)


def recompute(original):
    out, drift, changes = [], 0., 0
    combos = dictionaries()
    for condition in ("base", "shift", "shear", "bend", "weak"):
        for order in (3, 5):
            imgs = full_frames(condition, order)
            for width in (128, 64):
                curves = [project_direct(imgs, width, i, combos) for i in (7, 6)]
                for fam in "FTGP":
                    ids = [j for j, (a, b, d, f) in enumerate(combos)
                           if not j or (fam != "F" and (f == fam or f == "T"))]
                    ids = (np.array(ids)[:, None]*41 + np.arange(41)).ravel()
                    base = original[condition, width, fam]
                    row = {"condition": condition, "width": width, "law": fam, "order": order}
                    for j, side in enumerate(("7", "6")):
                        valid = ids[np.isfinite(curves[j][ids])]
                        pick = int(valid[np.argmax(curves[j][valid])]) if len(valid) else -1
                        different = pick != int(base["id"+side])
                        row["id"+side] = pick
                        row["count"+side] = len(valid)
                        if order == 3 and (different or len(valid) != int(base["count"+side])):
                            raise ArithmeticError(("candidate discrepancy", row))
                        changes += int(different)
                        for label, values in (("train", curves[j]), ("verify", curves[1-j])):
                            k = label + side
                            val = float(values[pick]) if pick >= 0 and np.isfinite(values[pick]) else None
                            row[k] = val
                            if order == 3:
                                if (val is None) != (not base[k]):
                                    raise ArithmeticError(("eligibility", k, row))
                                if val is not None:
                                    drift = max(drift, abs(val - float(base[k])))
                    out.append(row)
    if drift > 1e-9:
        raise ArithmeticError(drift)
    return dict(three_max_diff=drift, changed_ids_at_five=changes, samples=out)


if __name__ == "__main__":
    with (HERE/"predictions.csv").open(encoding="ascii", newline="") as src:
        base = {(r["condition"], int(r["width"]), r["family"]): r for r in csv.DictReader(src)
                if r["terrain"] == "flat" and r["g"] == "0"}
    results = recompute(base)
    path = HERE/"flat_check.json"
    if sys.argv[1:] == ["--record"]:
        with path.open("x", encoding="ascii", newline="\n") as f:
            f.write(json.dumps(results, allow_nan=False, indent=2) + "\n")
    elif sys.argv[1:] or results != json.loads(path.read_text("ascii")):
        raise ArithmeticError("flat replay")
    print("three_max_diff", results["three_max_diff"], "changed_ids_at_five", results["changed_ids_at_five"])
