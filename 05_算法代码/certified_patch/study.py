"""Predict or verify and score fresh profiles. CPU only."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from certified_patch import scan, propagate, shorten, T, Q
from certified_patch.artificial import observe, scoring, SEEDS, CASES
from relief_update import refine


def timed(fn, *args, **kwargs):
    start = perf_counter()
    value = fn(*args, **kwargs)
    return value, 1000*(perf_counter()-start)


def digest(*values):
    h = sha256()
    for value in values:
        if isinstance(value, np.ndarray):
            h.update(str((value.shape, value.dtype.str)).encode())
            h.update(value.tobytes())
        else:
            h.update(repr(value).encode())
    return h.hexdigest()


def predict(codes, lo, hi, verified):
    z = np.zeros(codes.shape[1:], dtype=np.float32)
    camera = np.array([[-.5, 0.], [.5, 0.]])
    images = codes.astype(np.float32)/Q
    gs, tg = timed(refine, images, z, camera, gsd_m=1., steps=40, device="cpu")
    c = gs["residual_m"].astype(float)
    initial = z.astype(float)
    if not np.isfinite(c).all():
        raise ArithmeticError("nonfinite proposal")
    sets = {}
    sets["single"], ts = timed(scan, lo, hi, scales=(1,))
    sets["raw"], tr = timed(scan, lo, hi, linked=False)
    sets["linked"], tp = timed(propagate, sets["raw"])
    sets["shift"], td = timed(scan, lo, hi, shift_m=("1/8", "1/8"))
    pred = dict(init=initial, gs=c, half=c/2)
    for method, outer in sets.items():
        pred[method], elapsed = timed(shorten, outer, initial, c, verified_nonempty=verified)
        if method == "linked":
            clip = elapsed
        if verified and outer.empty:
            raise AssertionError("empty outer set despite exact witness")
    if not verified:
        if not all(np.array_equal(pred[k], initial) for k in sets):
            raise AssertionError("no adoption for unknown optics")
        # Isolated counterfactual for scoring only. No nonempty assertion.
        lower, upper = sets["linked"].envelope_m()
        pred["if_ignored"] = initial.copy() if sets["linked"].empty else np.where(
            (lower > 0) & (c > 0), np.minimum(c, lower),
            np.where((upper < 0) & (c < 0), np.maximum(c, upper), initial))
    stamp = dict(data=digest(codes, lo, hi), proposal=digest(c),
                 intervals=digest(*(o.rows for o in sets.values())),
                 outputs=digest(*pred.values()))
    return pred, sets, stamp, dict(gs_ms=tg, single_scan_ms=ts, raw_ms=tr, link_ms=tp,
                                   clip_ms=clip, main_ms=tr+tp+clip, shift_scan_ms=td)


def inclusion(outer, z):
    return np.array([[any(a <= t*T <= b for a, b in point)
                      for t, point in zip(line, row)] for line, row in zip(z, outer.rows)])


def inspect(outer, z):
    lo, hi = outer.envelope_m()
    counts = np.array([[len(point) for point in row] for row in outer.rows])
    return dict(misses=int((~inclusion(outer, z)).sum()), empty=int((counts == 0).sum()),
                multi=int((counts > 1).sum()), parts_max=int(counts.max()),
                separates=int(((lo > 0) | (hi < 0)).sum()),
                mean_hull_m=float(np.mean(hi-lo)) if not outer.empty else None)


def score(meta, pred, sets):
    z, radial = scoring(meta["seed"], meta["case"])
    c = pred["gs"]
    exact = meta["case"] != "wrong"
    for name, h in pred.items():
        check = dict.fromkeys(("misses", "empty", "multi", "parts_max", "separates", "mean_hull_m"))
        if name in sets or name == "if_ignored":
            outer = sets["linked" if name == "if_ignored" else name]
            check = inspect(outer, z)
            if exact:
                if check["misses"]:
                    raise AssertionError("true witness removed")
                if radial is None and not inclusion(outer, -z).all():
                    raise AssertionError("opposite periodic solution removed")
                for target in (c, z):
                    if not ((np.minimum(0, target) <= h) & (h <= np.maximum(0, target))).all():
                        raise AssertionError("step crossed truth or proposal")
        err = h-z
        harm = abs(err)-abs(z)
        moved = h != 0
        full = moved & (h == c)
        region = dict(rim_abs_m=None, floor_abs_m=None, depth_abs_m=None, depth_bias_m=None)
        if radial is not None:
            rim = err[(radial >= 11) & (radial <= 13)].mean()
            floor = err[radial <= 3].mean()
            region = dict(rim_abs_m=abs(rim), floor_abs_m=abs(floor),
                          depth_abs_m=abs(rim-floor), depth_bias_m=rim-floor)
        yield dict(**meta, method=name, n=z.size, mae_m=abs(err).mean(), mse_m2=np.mean(err**2),
                   harm_n=int((harm > 0).sum()), max_harm_m=harm.max(initial=0.),
                   improved_n=int((harm < 0).sum()), moved_n=int(moved.sum()),
                   full_n=int(full.sum()), short_n=int((moved & ~full).sum()),
                   **region, **check)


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
        if path.read_text(encoding="utf-8") != body:
            raise RuntimeError("refusing to replace "+name)
    else:
        path.write_text(body, encoding="utf-8", newline="")


def run(mode):
    pool, stamps, timing = [], [], []
    for seed in SEEDS:
        paired = {}
        for name in CASES:
            meta = dict(seed=seed, case=name)
            (codes, low, high, raw), gen = timed(observe, seed, name)
            pred, sets, signature, times = predict(codes, low, high, name != "wrong")
            if name in ("plus", "blur"):
                paired[name] = (raw, digest(codes), signature)
            if name == "minus" and paired["plus"] != (raw, digest(codes), signature):
                raise AssertionError("identical periodic inputs required")
            if name == "wrong" and paired["blur"][:2] != (raw, digest(codes)):
                raise AssertionError("same blurred input required")
            pool.append((meta, pred, sets))
            stamps.append(dict(**meta, clean_integrals=raw, **signature))
            timing.append(dict(**meta, gen_ms=gen, **times))
            print(mode, seed, name, "ms gen=%.1f gs=%.1f main=%.1f" %
                  (gen, times["gs_ms"], times["main_ms"]), flush=True)
    if mode == "predict":
        save("predictions.csv", stamps)
        if not (HERE/"timing.csv").exists():
            save("timing.csv", timing)
        return
    if table(stamps) != (HERE/"predictions.csv").read_text(encoding="utf-8"):
        raise RuntimeError("replay differs before scoring")
    print(len(pool), "verified predictions")
    risk = [row for args in pool for row in score(*args)]
    save("risk.csv", risk)
    print(len(risk), "score rows, inclusion and ordered step checks passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("python", sys.version.split()[0], "numpy", np.__version__, "torch", torch.__version__,
          "threads", torch.get_num_threads())
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("predict", "score"))
    run(parser.parse_args().mode)
