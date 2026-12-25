"""Development only. Never accepts file paths or labels as predictor input."""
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
from certified_patch import T, scan
from guarded_gs import _compute, predict
from guarded_gs.artificial import CASES, SEEDS, generate, initial, scoring
from guarded_gs.inverse import box_bounds


def digest(*arrays):
    h = sha256()
    for a in arrays:
        if isinstance(a, np.ndarray):
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())
        else:
            h.update(repr(a).encode())
    return h.hexdigest()


def table(rows):
    f = StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".13g") if isinstance(v, float) else v for k, v in row.items()})
    return f.getvalue()


def save(name, rows):
    body = table(rows)
    path = HERE/name
    if path.exists():
        if path.read_text(encoding="utf-8") != body:
            raise RuntimeError("refusing to overwrite "+name)
    else:
        path.write_text(body, encoding="utf-8", newline="")


def replay(codes, z):
    # Public API plus independent reconstruction of the declared camera settings.
    out = predict(codes, z, verified_nonempty=True)
    coarse, tight = box_bounds(codes)
    camera = dict(shift_m=("1/16", "1/16"), slope="1/4", slopes=("-1/2", "1/2"),
                  gsd_m=1, cap_m=4, linked=True)
    sets = {name: scan(*boxes, scales=scale, **camera)
            for name, boxes, scale in (("loose", coarse, (1, 2, 4, 8)),
                                      ("single", tight, (1,)), ("guard", tight, (1, 2, 4, 8)))}
    for key, expected in zip(("lower", "upper"), sets["guard"].envelope_m()):
        np.testing.assert_array_equal(out[key], expected)
    return out, dict(coarse=coarse, tight=tight, sets=sets)


def audit(meta, raw, endpoints, z, out, trace):
    truth, r = scoring(meta["case"])
    low, high = trace["tight"]
    a, b = trace["coarse"]
    if not ((a <= low) & (low <= high) & (high <= b)).all():
        raise ArithmeticError("interval nesting")
    lost_raw = sum(not (int(l) <= val <= int(h))
                   for l, val, h in zip(low.flat, raw.flat, high.flat))
    if lost_raw:
        raise ArithmeticError("box enclosure omitted true integral")
    diagnostics = dict(**meta, boxes=raw.size, error_endpoint_n=endpoints,
                       misses=lost_raw, coarse_codes=(b-a).mean(), tight_codes=(high-low).mean(),
                       halo_near_codes=(high-low)[..., [0, -1]].mean(),
                       center_codes=(high-low)[..., 16].mean())
    rows = []
    c = out["proposal"]
    for method in ("initial", "proposal", "half", "loose", "single", "guard"):
        v = z if method == "initial" else out[method]
        stats = dict(height_misses=None, multi_n=None, parts_max=None,
                     separated_n=None, hull_mean_m=None)
        if method in trace["sets"]:
            outer = trace["sets"][method]
            l, u = outer.envelope_m()
            losses = sum(not any(left <= t*T <= right for left, right in p)
                         for line, row in zip(outer.rows, truth) for p, t in zip(line, row))
            parts = [len(p) for line in outer.rows for p in line]
            if outer.empty or losses:
                raise ArithmeticError("geometric enclosure omitted truth")
            for end in (truth, c, out["guard"]):
                if not ((np.minimum(z, end) <= v) & (v <= np.maximum(z, end))).all():
                    raise ArithmeticError("step outside proposal/true/guard segment")
            stats = dict(height_misses=losses, multi_n=sum(p > 1 for p in parts),
                         parts_max=max(parts), separated_n=int(((l > z) | (u < z)).sum()),
                         hull_mean_m=(u-l).mean())
        err = v-truth
        delta = abs(err)-abs(z-truth)
        moved = v != z
        full = moved & (v == c)
        if method in trace["sets"] and ((delta > 0).any() or not np.array_equal(delta < 0, moved)):
            raise ArithmeticError("no exact improvement for a protected update")
        rim = err[(11 <= r) & (r <= 13)].mean()
        floor = err[r <= 3].mean()
        rows.append(dict(**meta, method=method, n=z.size, mae_m=abs(err).mean(),
                         depth_abs_m=abs(rim-floor), depth_bias_m=rim-floor,
                         rim_abs_m=abs(rim), floor_abs_m=abs(floor), moved_n=int(moved.sum()),
                         full_n=int(full.sum()), short_n=int((moved & ~full).sum()),
                         harmed_n=int((delta > 0).sum()), worst_m=delta.max(initial=0.),
                         **stats))
    return rows, diagnostics


def run(mode):
    stamps, times, pool = [], [], []
    for seed in SEEDS:
        for case in CASES:
            meta = dict(seed=seed, case=case)
            start = perf_counter()
            codes, raw, endpoints = generate(seed, case)
            z = initial()
            gen = 1000*(perf_counter()-start)
            if mode == "predict":
                trace = {}
                out = _compute(codes, z, True, trace)
                times.append(dict(**meta, generate_ms=gen,
                                  **{k: v for k, v in trace.items() if k.endswith("_ms")}))
            else:
                out, trace = replay(codes, z)
            stamp = dict(**meta, inputs=digest(codes, z),
                         **{k: digest(a) for k, a in out.items()},
                         boxes=digest(*trace["coarse"], *trace["tight"]),
                         sets=digest(*(s.rows for s in trace["sets"].values())))
            stamps.append(stamp)
            if mode == "score":
                pool.append((meta, raw, endpoints, z, out, trace))
            print(mode, seed, case, "wall_ms=%.1f" % (1000*(perf_counter()-start)), flush=True)
    if mode == "predict":
        save("predictions.csv", stamps)
        if not (HERE/"timing.csv").exists():
            save("timing.csv", times)
        return
    if table(stamps) != (HERE/"predictions.csv").read_text(encoding="utf-8"):
        raise RuntimeError("prediction mismatch before scoring")
    print(len(stamps), "public API replays verified before scoring")
    risk, sensor = [], []
    for entry in pool:
        rows, diagnostics = audit(*entry)
        risk.extend(rows)
        sensor.append(diagnostics)
    save("risk.csv", risk)
    save("sensor.csv", sensor)
    print(len(risk), "risk rows; inclusion, nesting and step checks passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(sys.version.split()[0], np.__version__, torch.__version__, torch.get_num_threads())
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("predict", "score"))
    run(p.parse_args().mode)
