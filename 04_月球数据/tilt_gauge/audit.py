"""R161 fixed-grid audit. Run from the worktree root with the local A cache."""
import argparse
import json
from pathlib import Path

import numpy as np

from gauge import (RATE, anchor, angular_bound, cameras, correction, designs, differential,
                   ground_jac, norm, project, require, singular, unit, world)

HERE = Path(__file__).resolve().parent
AXES = ((-64, -44, -20, 0, 20, 44, 64), (-54, -32, -10, 10, 32, 54))
POINTS = np.array([(x, y) for a in AXES for y in a for x in a], float)
MODELS = ("raw", "shift", "rigid", "line", "affine", "spin", "drift")
KS = np.arange(-7, 8)


def grid(width):
    rel = np.tile(POINTS*(width/128.), (15, 1))
    return rel, rel + np.column_stack((KS*0., KS*256.)).repeat(85, axis=0)


def basis(pair, en, h0):
    q1, q2 = (project(c, en, h0) for c in pair)
    j1, j2 = (ground_jac(c, en, h0, q) for c, q in zip(pair, (q1, q2)))
    w = np.linalg.solve(j1[:, :, :2], j1[:, :, 2:])[:, :, 0]
    d = j2[:, :, 2]-(j2[:, :, :2] @ w[..., None])[:, :, 0]
    return q1, q2, j1, j2, w, d


def finite(pair, en, h0, dh):
    q1, q2 = (project(c, en, h0+dh) for c in pair)
    new, error = anchor(pair[0], en, h0, q1)
    flat = project(pair[1], new, h0)
    p = world(new, h0)
    return q1, q2, new, error, flat, p


def eval_group(c, p, flat, target, a, design0, y, rows):
    fit = rows % 85 < 49
    check = np.isin(rows % 85, (0, 6, 24, 42, 48))
    out = {}
    origin = flat[fit].mean(axis=0)
    des = designs(flat-origin, a, c.seconds)
    for name in MODELS:
        if name == "raw":
            free, pred, size, rate, scale, extra, coef = 0., flat, 0., 0., 1., 0., []
            sv = np.linalg.svd(y.reshape(-1, 2), compute_uv=False)/np.sqrt(len(y))
        else:
            pred, size, rate, scale, free, extra, coef = correction(
                c, name, des[name], p, flat, target, origin, fit)
            sv = singular(design0[name], y)
        err = norm(target-pred)
        hit = np.any(np.floor(pred+.5) != np.floor(target+.5), axis=1)
        result = dict(rms=np.sqrt(np.mean(err[~fit]**2)), peak=err.max(),
                      train=err[fit].max(), test=err[~fit].max(), flips=int(hit.sum()),
                      sv=sv.tolist(), free_max=norm(target-flat-free).max(),
                      size=size, rate=rate, scale=scale, extra=extra)
        if name in ("spin", "drift"):
            rate_limit = 0. if name == "spin" else RATE
            low, req, amp = angular_bound(c, p[check], target[check], rate_limit)
            require(low <= err.max()+1.e-8, "contradictory physical bound")
            result.update(lower=low, need_rate=req, need_angle=amp)
        if name != "raw":
            result.update(origin=origin.tolist(), coef=coef.tolist())
        out[name] = result
    return out


def run_case(pair, constants, rel, en, h0, n, mode):
    c1, c2 = pair
    q10, q20, j1, j2, w, d = constants
    xy = en if mode == "global" else rel
    dh = xy @ (.01*n)
    q1, q2, new, error, flat, p = finite(pair, en, h0, dh)
    a = differential(c2, p, flat)[1]
    a0 = differential(c2, world(en, h0), q20)[1]
    y = d[:, :, None] * (.01*xy[:, None, :])
    peak1 = norm(q1-q10)
    out = []
    for i in ([15] if mode == "global" else range(15+(h0 == 0.))):
        ix = np.arange(len(en)) if i == 15 else np.arange(i*85, (i+1)*85)
        des0 = designs(q20[ix]-q20[ix].mean(axis=0), a0[ix], c2.seconds)
        models = eval_group(c2, p[ix], flat[ix], q2[ix], a[ix], des0, y[ix], ix)
        result = dict(k="all" if i == 15 else int(KS[i]), a1_fixed=peak1[ix].max(),
                      a1_close=error[ix].max(), moved=norm(en[ix]-new[ix]).max(),
                      lin_diff=norm((q2-flat-d*dh[:, None])[ix]).max(), models=models)
        if i < 15:
            k = 85*i+24
            # Constant-jet prediction, including the exact finite-slope denominator.
            s = .01*n
            f = np.outer(d[k], s @ np.linalg.inv(j2[k, :, :2]))/(1.+s@w[k])
            residual = q2[ix]-flat[ix]-(flat[ix]-q20[k]) @ f.T
            result.update(jet=norm(residual).max(), d0=d[k].tolist(),
                          signal_variation=norm((d[ix]-d[k])*dh[ix, None]).max())
        out.append(result)
    return out


def summary(values):
    """Report worst windows and all decisions. Bit i is k=i-7, bit 0 for joint."""
    def mask(a):
        return format(sum(int(x) << i for i, x in enumerate(a)), "x")

    ms = {}
    for name in MODELS:
        items = [x["models"][name] for x in values]
        peaks = [x["peak"] for x in items]
        lo = [x.get("lower", 0.) for x in items]
        row = [min(peaks), max(peaks), max(x["rms"] for x in items),
               sum(x["flips"] for x in items), mask(u <= .01 for u in peaks),
               mask(u <= .1 for u in peaks), min(x["scale"] for x in items),
               max(x["size"] for x in items), max(x["rate"] for x in items),
               max(x["free_max"] for x in items)]
        if name in ("spin", "drift"):
            row += [min(lo), max(lo), mask(u > .01 for u in lo),
                    max(x["need_rate"] for x in items), max(x["need_angle"] for x in items),
                    max(x["extra"] for x in items)]
        ms[name] = row
    common = {k: max(x[k] for x in values)
              for k in ("a1_fixed", "a1_close", "moved", "lin_diff", "jet", "signal_variation")
              if k in values[0]}
    return dict(**common, models=ms)


def run(pair):
    c1, c2 = pair
    center = np.zeros((1, 2))
    j = ground_jac(c2, center, 0., project(c2, center, 0.))[0, 1, :2]
    ns = {"E": np.array([1., 0.]), "N": np.array([0., 1.]), "L": unit(j),
          "C": unit(np.array([-j[1], j[0]]))}
    record = dict(seconds_per_line=c2.seconds, L=ns["L"].tolist(), cases={}, sv={})
    complete = {}
    for h0, width in [(0, w) for w in (128, 64, 32, 16)]+[(-1000, 128), (1000, 128)]:
        rel, en = grid(width)
        constants = basis(pair, en, h0)
        if width == 128 and not h0:
            central = np.arange(24, len(en), 85)
            j1, j2, w, d = (a[central] for a in constants[2:])
            det = np.abs(np.linalg.det(np.stack((j1[:, 1, :2], j2[:, 1, :2]), axis=1)))
            record.update(centers=dict(d=d.tolist(), w=w.tolist(), line_det=det.tolist(),
                                       J1=j1[7].tolist(), J2=j2[7].tolist()))
        for direction, n in ns.items():
            if h0 and direction not in ("E", "N"):
                continue
            modes = ["reset", "global"] if h0 == 0 else ["reset"]
            for mode in modes:
                values = run_case(pair, constants, rel, en, h0, n, mode)
                groups = {"local": values[:15]} if mode == "reset" else {}
                if h0 == 0:
                    groups[mode] = [values[-1]]
                for group, val in groups.items():
                    key = f"{h0}/{width}/{group}"
                    if direction == "E":
                        record["sv"][key] = {
                            name: np.array([x["models"][name]["sv"] for x in val]).max(axis=0).tolist()
                            for name in MODELS}
                    key += "/"+direction
                    complete[key] = val
                    record["cases"][key] = summary(val)
    return record, complete


def rounded(x):
    if isinstance(x, (float, np.floating)):
        return float(format(x, ".8g"))
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return list(map(rounded, x))
    return x


def encode(result):
    return json.dumps(rounded(result), ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group()
    cmd.add_argument("--record", action="store_true")
    cmd.add_argument("--case", help="e.g. 0/128/local/E")
    args = parser.parse_args()
    record, cases = run(cameras())
    dest = HERE/"summary.json"
    if args.record:
        dest.write_text(encode(record), encoding="utf-8", newline="\n")
    elif args.case:
        print(json.dumps(rounded(cases[args.case]), indent=2, allow_nan=False))
    else:
        require(dest.read_text(encoding="utf-8") == encode(record), "different numerical output")
        print("R161 verified:", len(cases), "summaries,", sum(map(len, cases.values())),
              "groups,", len(MODELS), "models")
