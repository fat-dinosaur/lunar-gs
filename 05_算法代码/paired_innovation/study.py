"""Synthetic-only prediction and replay. No external data or path arguments."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter
import scipy
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from relief_update import refine as forward
from relief_inverse import refine as inverse
from paired_innovation import refine
from paired_innovation.artificial import inputs, reference, X, Y, G, SEEDS, CASES

METHODS = ("stereo", "prior", "gs", "inverse", "traditional", "p_direct", "p_gs", "p_inverse")
LENGTHS = (20, 40, 60, 80, 100)


def digest(*arrays):
    h = sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def timed(fn, *args, **kwargs):
    start = perf_counter()
    result = fn(*args, **kwargs)
    return result, 1000*(perf_counter()-start)


def fit(im, plane, stereo, s):
    # 4b7d6e0 optimize settings. No evaluation masks or project imports.
    options = dict(gsd_m=G, steps=40, device="cpu", max_abs_m=60., max_update_m=2.5,
                   anchor=.00020, curvature=.00065, affine=True)
    args = im, stereo-plane, s
    prior, t0 = timed(forward, *args, photo=False, **options)
    gs, t1 = timed(forward, *args, photo=True, **options)
    inv, t2 = timed(inverse, *args, method="pair", kernel="cubic", mismatch=False,
                    photo=True, **options)
    if not all(np.array_equal(prior["valid"], obj["valid"]) for obj in (gs, inv)):
        raise ArithmeticError("inconsistent frozen supports")
    p, a, b = [obj["residual_m"]+plane for obj in (prior, gs, inv)]
    result, t3 = timed(refine, im, plane, stereo, p, a, b, s, gsd_m=G)
    diag = result["diagnostics"]
    pred = dict(stereo=stereo, prior=p, gs=a, inverse=b, traditional=result["traditional"],
                p_direct=diag["p_direct"], p_gs=result["p_gs"], p_inverse=result["p_inverse"])
    mask = np.isfinite(p)
    for name, field in pred.items():
        if not np.array_equal(mask, np.isfinite(field)):
            raise ArithmeticError("support changed: "+name)
        if abs(field[mask]-stereo[mask]).max() > 2.501:
            raise ArithmeticError("excessive step")
    for candidate in ("gs", "inverse"):
        v = pred["p_"+candidate]
        if not ((np.minimum(p, pred[candidate])[mask] <= v[mask]) &
                (v[mask] <= np.maximum(p, pred[candidate])[mask])).all():
            raise ArithmeticError("gate extrapolated")
    times = dict(prior_ms=t0, gs_ms=t1, inverse_ms=t2, refine_ms=t3)
    return pred, diag, times


def pairs(mask):
    for length in LENGTHS:
        for angle in (0, 45, 90, 135):
            dx, dy = length/2*np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
            for mx, my in ((0, 0), (-18, -12), (18, 12)):
                pair = []
                for sign in (-1, 1):
                    disk = (X-mx-sign*dx)**2+(Y-my-sign*dy)**2 <= 25+1.e-10
                    idx = np.flatnonzero(mask & disk)
                    if len(idx)*2 < disk.sum():
                        break
                    pair.append(idx)
                if len(pair) == 2:
                    yield length, *pair


def peak(height, plane, mask):
    mass = gaussian_filter(mask.astype(float), 2.)
    surface = gaussian_filter(np.where(mask, height-plane, 0.), 2.)/np.maximum(mass, 1.e-12)
    window = mask & (abs(X) <= 48) & (abs(Y) <= 48)
    idx = np.argmax(np.where(window, surface, -np.inf))
    return np.array([X.flat[idx], Y.flat[idx]])


def score(info, plane, pred, diag):
    truth = reference(info["case"])
    prior = pred["prior"]
    mask = np.isfinite(prior)
    edges = list(pairs(mask))
    target = peak(truth, plane, mask)
    mn = int(mask.sum())
    audit = dict(**info, cells=mn, edges=len(edges), split=diag["split"],
                 support_n=int(diag["support"].sum()), eligible_n=int(diag["eligible"].sum()),
                 nonzero_n=int((diag["limit_m"] != 0).sum()),
                 avg_limit_m=abs(diag["limit_m"][mask]).mean())
    rows = []
    for name, value in pred.items():
        e = (value-truth).ravel()
        errors = np.array([abs(e[right].mean()-e[left].mean()) for _, left, right in edges])
        per_length = {}
        for length in LENGTHS:
            group = errors[[k == length for k, _, _ in edges]]
            per_length["length_"+str(length)+"_m"] = group.mean() if len(group) else None
            per_length["n_"+str(length)] = len(group)
        step = abs((value-prior)[mask])
        position = peak(value, plane, mask)
        rows.append(dict(**info, method=name, cells=mn, pairs=len(edges),
                         pair_mae_m=errors.mean(), pair_max_m=errors.max(),
                         mae_m=abs(e[mask.ravel()]).mean(), moved_n=int((step > 0).sum()),
                         abs_step_m=step.mean(), peak_error_m=np.linalg.norm(position-target),
                         peak_dx_m=position[0]-target[0], peak_dy_m=position[1]-target[1],
                         **per_length))
    return rows, audit


def table(rows):
    f = StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".13g") if isinstance(v, float) else v for k, v in row.items()})
    return f.getvalue()


def save(name, rows):
    path = HERE/name
    body = table(rows)
    if path.exists():
        if path.read_text(encoding="utf8") != body:
            raise RuntimeError("refuse to replace "+name)
    else:
        path.write_text(body, encoding="utf8", newline="")


def run(mode):
    stamps, timing, pool = [], [], []
    for seed in SEEDS:
        previous = None
        for case in CASES:
            info = dict(seed=seed, case=case)
            arrays, gen_ms = timed(inputs, seed, case)
            signature = digest(*arrays)
            if case == "twin":
                if previous != signature:
                    raise AssertionError("twin must be indistinguishable")
                # Same frozen estimates for bitwise identical inputs. No duplicate timer.
            else:
                pred, diag, times = fit(*arrays)
                timing.append(dict(**info, generate_ms=gen_ms, **times))
            if case == "peak":
                previous = signature
            stamps.append(dict(**info, inputs=signature, **{m: digest(pred[m]) for m in METHODS},
                               evidence=digest(*(diag[k] for k in
                                                ("support", "eligible", "limit_m", "gain_01", "gain_10")))))
            pool.append((info, arrays[1], pred, diag))
            print(mode, seed, case, "duplicate" if case == "twin" else
                  "ms prior=%.0f gs=%.0f inv=%.0f refine=%.1f" % tuple(times.values()), flush=True)
    if mode == "predict":
        save("predictions.csv", stamps)
        if not (HERE/"timing.csv").exists():
            save("timing.csv", timing)
        return
    if table(stamps) != (HERE/"predictions.csv").read_text(encoding="utf8"):
        raise RuntimeError("prediction replay differs before scoring")
    print(len(stamps), "replays verified before scoring")
    rows, audit = [], []
    for info, plane, pred, diag in pool:
        r, d = score(info, plane, pred, diag)
        rows.extend(r)
        audit.append(d)
    save("risk.csv", rows)
    save("diagnostics.csv", audit)
    print(len(rows), "risk rows")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(sys.version.split()[0], np.__version__, scipy.__version__, torch.__version__,
          "threads", torch.get_num_threads())
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("predict", "score"))
    run(parser.parse_args().mode)
