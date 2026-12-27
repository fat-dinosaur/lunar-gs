"""Summaries for 15 nominal A positions. --case returns the actual synthetic witnesses."""
import argparse
import json
import numpy as np

from ratio import (HERE, LAWS, directions, finite_bounds, geometry, profile, ratio, require,
                   response, robust, worst)
from footprint import match, weights, ratio_range


def limits(xs):
    return [min(xs), max(xs)]


def wave(views, target, key):
    """Exact average of cos(2 pi east/1m) over the local uniform pixel parallelogram."""
    m = np.array([np.prod(np.sinc(np.linalg.inv(v[key][:, :2])[0])) for v in views])
    require(abs(m[0]-m[1]) > 1.e-10, "singular wave")
    b = .4*(target[1]-target[0])/(m[1]-m[0])
    a = .4*target[0]-b*m[0]
    require(abs(a+b*m-.4*target) < 1.e-14, "wave reconstruction")
    return dict(a=a, b=b, low=a-abs(b), high=a+abs(b), valid=bool(0. < a-abs(b) and a+abs(b) <= 1.))


def forward(rows, ws, law, p):
    results = []
    for row, (w, shifted) in zip(rows, ws):
        r0 = response(row, [0., 0.], *law)[0]
        rp = response(row, p, *law)[0]
        target = rp/r0
        t, rho = match(w, target)
        st, rho_s = match(shifted, target)
        z = .4*rp
        require(abs((w @ rho)*r0-z) < 5.e-14, "both entries must agree")
        results.append(dict(k=row["k"], dlog=np.log(target[1]/target[0]),
                            t=t, rho=rho, shifted_t=st, shifted_rho=rho_s,
                            readings=z, wave=wave(row["views"], target, "J"),
                            fd_wave=wave(row["views"], target, "J_fd")))
    return results


def run(rows):
    design = robust(rows)
    axes = dict(**directions(rows), M=design["direction"])
    groups, cases, support = {}, {}, []
    ws = []
    for row in rows:
        a, common, w = weights(row, 0.)
        _, common_s, shifted = weights(row, .01)
        ws.append((w, shifted))
        support.append(dict(k=row["k"], area=a, common=common, shift_common=common_s,
                            q=w[:, 0], q_shift=shifted[:, 0],
                            log_1pct=ratio_range(w, .396, .404),
                            shift_log_1pct=ratio_range(shifted, .396, .404)))
    for name, vec in axes.items():
        group = dict(en=vec, min_signed=worst(rows, vec)[0], finite={})
        for sign in (-1, 1):
            delta = np.array([finite_bounds(row, sign*.01*vec) for row in rows])
            group["finite"][str(sign)] = [delta.min(), delta.max()]
            for law, spec in LAWS.items():
                key = f"{name}/{sign}/{law}"
                data = forward(rows, ws, spec, sign*.01*vec)
                cases[key] = data
                logs = np.array([x["dlog"] for x in data])
                item = dict(dlog=limits(logs), center=logs[7], free_gain=np.ptp(logs)/2.,
                            t=limits([x["t"] for x in data]),
                            shifted_t=limits([x["shifted_t"] for x in data]),
                            invalid=sum(not np.all((x["rho"] > 0.) & (x["rho"] <= 1.) &
                                                   (x["shifted_rho"] > 0.) & (x["shifted_rho"] <= 1.))
                                        for x in data))
                for key2 in ("wave", "fd_wave"):
                    item[key2] = [min(x[key2]["low"] for x in data),
                                  max(x[key2]["high"] for x in data),
                                  sum(not x[key2]["valid"] for x in data)]
                group[f"{sign}/{law}"] = item
        groups[name] = group
    return dict(design=design, directions=groups, support=support,
                profiles={n: profile(rows, l) for n, l in LAWS.items()}), cases


def clean(x, digits):
    if isinstance(x, np.ndarray):
        return clean(x.tolist(), digits)
    if isinstance(x, list):
        return [clean(v, digits) for v in x]
    if isinstance(x, dict):
        return {k: clean(v, digits) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return float(format(x, f".{digits}g"))
    return x


def encode(data, digits):
    return json.dumps(clean(data, digits), allow_nan=False, separators=(",", ":"))+"\n"


def archive(rows, result, save=False):
    for file, raw in (("vectors.json", encode(rows, 15)), ("result.json", encode(result, 10))):
        path = HERE/file
        if save:
            path.write_text(raw, encoding="utf8", newline="\n")
        else:
            require(path.read_text(encoding="utf8") == raw, file+" replay drift")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--record", action="store_true")
    opt.add_argument("--case", help="e.g. M/1/LS or L/-1/mix19")
    args = parser.parse_args()
    rows = geometry()
    summary, cases = run(rows)
    if args.case:
        print(json.dumps(clean(cases[args.case], 15), indent=2, allow_nan=False))
    else:
        archive(rows, summary, args.record)
        print("15 A centres,", len(cases), "cases per centre")
