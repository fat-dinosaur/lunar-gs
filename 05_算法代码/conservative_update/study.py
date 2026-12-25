"""Precommitted protocol. predict emits hashes only. score verifies before labels."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.ndimage import map_coordinates
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from relief_update import refine as forward
from relief_inverse import refine as inverse
from conservative_update import feasible, restrict
from conservative_update.synthetic import BLOCKS, CASES, inputs, reference_for_scoring

CROP = np.s_[9:-9, 9:-9]


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        v = np.ascontiguousarray(a)
        h.update(str((v.dtype.str, v.shape)).encode("ascii"))
        h.update(v.tobytes())
    return h.hexdigest()


def run_time(fn, *args, **kwargs):
    start = perf_counter()
    result = fn(*args, **kwargs)
    return result, (perf_counter()-start)*1.e3


def discrepancy(images, z, s):
    y, x = np.indices(z.shape)
    pull = [map_coordinates(im.astype(float), (y+dy*z/2, x+dx*z/2),
                            order=1, mode="constant", cval=np.nan)
            for im, (dx, dy) in zip(images, s)]
    return abs(pull[1]-pull[0])


def predict(images, init, s):
    gs, t_g = run_time(forward, images, init, s)
    inv, t_i = run_time(inverse, images, init, s, method="pair", kernel="sinc")
    step, back = gs["residual_m"].astype(float), inv["residual_m"].astype(float)
    z = init.astype(float)
    band, t_b = run_time(feasible, images, init, s)
    out, t_r = run_time(restrict, band, step)
    agree = np.where((step-z)*(back-z) > 0,
                     np.where(abs(step-z) < abs(back-z), step, back), z)
    better = discrepancy(images, step, s) < discrepancy(images, z, s)
    pred = dict(init=z, never=z.copy(), gs=step, inverse=back, half=(z+step)/2,
                agree=agree, reuse=np.where(better, step, z), bounded=out["residual_m"])
    if not all(np.isfinite(val).all() for val in pred.values()):
        raise ArithmeticError("unexpected nonfinite estimate")
    if not np.array_equal(pred["init"], pred["never"]):
        raise AssertionError("always-reject control")
    signature = dict(inputs=digest(images, init, s),
                     **{name: digest(val) for name, val in pred.items()},
                     band=digest(*(out[k] for k in ("support", "veto", "lower_m", "upper_m",
                                                    "sigma", "accepted", "shrunk", "kept"))))
    times = dict(gs_ms=t_g, inverse_ms=t_i, band_ms=t_b, restrict_ms=t_r, extra_ms=t_b+t_r)
    return pred, out, signature, times


def upper5(d):
    k = int(np.ceil(d.size*.05))
    return np.maximum(np.sort(d.ravel())[-k:], 0).mean()


def summary(z, init, truth, radial):
    e = z-truth
    h = abs(e)-abs(init-truth)
    m = z != init
    dif = np.concatenate([np.diff(e, axis=k).ravel() for k in (0, 1)])
    peak = dict(rim_m=None, floor_m=None, depth_bias_m=None, depth_abs_m=None)
    if radial is not None:
        rim = e[(radial >= .90) & (radial <= 1.10)].mean()
        floor = e[radial <= .35].mean()
        peak = dict(rim_m=abs(rim), floor_m=abs(floor),
                    depth_bias_m=rim-floor, depth_abs_m=abs(rim-floor))
    return dict(n=e.size, update=m.mean(), mae_m=abs(e).mean(), mse_m2=np.mean(e**2),
                delta_mae_m=h.mean(), harm=(h > 0).mean(), tail5_m=upper5(h),
                worst_m=h.max(initial=0), diff_mae_m=abs(dif).mean(),
                moved_n=m.sum(), moved_harm_n=(h[m] > 0).sum(),
                moved_init_sum_m=abs(init[m]-truth[m]).sum(), moved_sum_m=abs(e[m]).sum(),
                **peak)


def audit(out, z, truth):
    lo, hi, kept, full, shrunk, veto, ok, w = (
        out[k][CROP] for k in ("lower_m", "upper_m", "kept", "accepted",
                               "shrunk", "veto", "support", "delta_m"))
    b = truth-z
    cover = (lo <= b) & (b <= hi)
    got = np.isfinite(lo)
    move = ~kept
    missed = move & ~cover
    harm = abs(b-w)-abs(b)
    bound = np.where(cover, -abs(w), abs(w))
    if not np.all(harm <= bound+1.e-12) or harm.mean() > bound.mean()+1.e-12:
        raise ArithmeticError("pointwise or fixed-denominator inequality")
    if not np.all(kept*1+full+shrunk == 1) or np.any((w != 0) != move):
        raise ArithmeticError("partition")
    if not np.allclose(harm[cover], -abs(w[cover]), rtol=0, atol=1.e-12):
        raise ArithmeticError("covered-step identity")
    return dict(n=z.size, support=ok.mean(), veto=veto.mean(), interval=got.mean(),
                contains=cover.mean(), outside_search=(abs(b) > 6).mean(),
                full=full.mean(), shrunk=shrunk.mean(), kept=kept.mean(),
                moved_n=move.sum(), missed_moved_n=missed.sum(),
                wrong_n=(harm > 0).sum(), missed_step_m=np.mean(abs(w)*~cover),
                covered_step_m=np.mean(abs(w)*cover), upper_m=bound.mean(),
                delta_mae_m=harm.mean(), sigma0=out["sigma"][0], sigma1=out["sigma"][1])


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return stream.getvalue()


def reasons(out):
    """Descriptive rejection partition, using only pre-score arrays."""
    lo, hi, ok, veto, kept = (out[k][CROP] for k in
                              ("lower_m", "upper_m", "support", "veto", "kept"))
    found = np.isfinite(lo)
    zero = (lo <= 0) & (hi >= 0)
    reasons = dict(veto=veto, unsupported=~veto & ~ok, no_solution=ok & ~found,
                   spans_zero=zero, one_sided_rejected=found & ~zero & kept,
                   moved=~kept)
    if not np.all(sum(reasons.values()) == 1):
        raise AssertionError("reason partition")
    return dict(n=kept.size, **{k: int(v.sum()) for k, v in reasons.items()},
                entire_search=int(((lo == -6) & (hi == 6)).sum()))


def save(stem, rows):
    path = HERE/(stem+".csv")
    body = table(rows)
    if path.exists():
        if path.read_text(encoding="utf-8") != body:
            raise RuntimeError("refuse to replace evidence: "+path.name)
    else:
        path.write_text(body, encoding="utf-8", newline="")


def speed():
    y, x = np.indices((97, 97))
    s = np.array([[-.31, -.17], [.16, .13]])
    data = np.array([.5+.12*np.cos(.7*(x-ax*.625)+.3*(y-ay*.625))
                     for ax, ay in s], dtype=np.float32)
    z = np.zeros_like(x, np.float32)
    for _ in range(3):
        result, gs = run_time(forward, data, z, s)
        band, t_b = run_time(feasible, data, z, s)
        _, t_r = run_time(restrict, band, result["residual_m"])
        print("analytic97 gs_ms=%.3f band_ms=%.3f restrict_ms=%.3f" % (gs, t_b, t_r),
              flush=True)


def run(mode, split):
    stem = split+"_"
    pool, signatures, runtimes = [], [], []
    for block in BLOCKS[split]:
        seen = None
        for name in CASES:
            pred, out, signature, times = predict(*inputs(block, name))
            if name == "rich":
                seen = signature
            if name == "twin" and signature != seen:
                raise AssertionError("indistinguishable pair must be identical")
            info = dict(block=block[0] if split == "new" else "3121-4117", case=name)
            signatures.append(dict(**info, **signature))
            runtimes.append(dict(**info, **times))
            pool.append((block, info, pred, out))
            print(mode, info["block"], name, "ms %.0f %.0f +%.2f" %
                  (times["gs_ms"], times["inverse_ms"], times["extra_ms"]), flush=True)
    if mode == "predict":
        save(stem+"predictions", signatures)
        # Preserve original timing on a second, deterministic replay.
        if not (HERE/(stem+"timing.csv")).exists():
            save(stem+"timing", runtimes)
        return
    if table(signatures) != (HERE/(stem+"predictions.csv")).read_text(encoding="utf-8"):
        raise RuntimeError("prediction verification failed before scoring")
    print(len(pool), "verified before scoring")
    rows, diag, why = [], [], []
    for block, info, pred, out in pool:
        why.append(dict(**info, **reasons(out)))
        truth, radius = reference_for_scoring(block, info["case"])
        z = pred["init"][CROP]
        truth = truth[CROP]
        radial = None if radius is None else radius[CROP]
        for method, v in pred.items():
            stats = summary(v[CROP], z, truth, radial)
            rows.append(dict(**info, method=method, **stats))
        diag.append(dict(**info, **audit(out, z, truth)))
    save(stem+"risk", rows)
    save(stem+"audit", diag)
    save(stem+"reasons", why)
    print(len(rows), "risk rows;", len(diag), "interval checks passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__,
          "torch", torch.__version__, "threads", torch.get_num_threads())
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("predict", "score", "speed"))
    p.add_argument("split", choices=BLOCKS, nargs="?")
    args = p.parse_args()
    if args.mode == "speed":
        speed()
    elif args.split:
        run(args.mode, args.split)
    else:
        p.error("specify dev or new")
