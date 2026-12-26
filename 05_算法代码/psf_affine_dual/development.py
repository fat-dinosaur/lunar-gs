"""Only the four preregistered non-secret development groups. No input paths."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import psutil
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

from . import certify, interval, safe_step, verify
from .proof import DIFF, FULL, INFLATE
from .test_affine import sine

GAIN_BIAS = ((.75, -.125), (.75, .125), (1.25, -.125), (1.25, .125))
RULES = (FULL, DIFF, INFLATE)


def queries():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"04_月球数据"))
    from psf_pairs import generate
    for group, (g, b) in enumerate(GAIN_BIAS):
        for row in generate(bytes(range(32)), group):
            z = g*row["ideal_z"]+b+(row["z"]-row["ideal_z"])
            for m in (4, 8):
                section = slice(8-m, 9+m)
                args = row["y"][section].copy(), z[section].copy(), row["eps"]
                yield args, (row["level"], m, row["d"], g, b)


def timed(args, mode):
    start = perf_counter()
    c = certify(*args, mode=mode)
    elapsed = perf_counter()-start
    body = json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    start = perf_counter()
    hull = verify(*args, json.loads(body))
    replay = perf_counter()-start
    x = safe_step(0., .5 if hull[0] > 0 else -.5, hull)
    return dict(hull=hull, step=x, gain=c["gain"], status=c["status"],
                proofs=len(c["cuts"]), bytes=len(body), seconds=elapsed, replay_s=replay,
                inflated=c["inflated"], fingerprint=sha256(body).hexdigest())


def measure(rows):
    zero = [r["abs_d"] for r in rows]
    out = dict(n=len(rows), zero_mae=float(np.mean(zero)), outside=sum(r["outside"] for r in rows))
    for mode in RULES:
        tests = [r[mode] for r in rows]
        out[mode] = dict(direction=sum(v["dir"] for v in tests),
                         width=float(np.mean([v["width"] for v in tests])),
                         mae=float(np.mean([v["mae"] for v in tests])),
                         gain_width=float(np.mean([v["gain_width"] for v in tests])),
                         full_domain=sum(v["width"] == 1 for v in tests),
                         statuses=dict(Counter(v["status"] for v in tests)))
    out["tighter"] = sum(r[FULL]["width"] < r[INFLATE]["width"] for r in rows)
    return out


def summary(seq):
    return dict(mean=float(np.mean(seq)), median=float(np.median(seq)),
                p95=float(np.quantile(seq, .95)), maximum=float(np.max(seq)))


def run():
    start = perf_counter()
    interval(*sine(4, .125, .88, .0625, 2**-10))
    cold = perf_counter()-start
    if any(x["num_threads"] != 1 for x in threadpool_info()):
        raise RuntimeError("one thread required")
    exceptions, rows, digest = [], [], sha256()
    for i, (args, meta) in enumerate(queries()):
        # Each solver gets fresh arrays, never meta. No separate proposal is needed.
        results = {mode: timed((args[0].copy(), args[1].copy(), args[2]), mode) for mode in RULES}
        level, m, d, g, b = meta
        eps = args[2]
        r = dict(level=level, m=m, abs_d=abs(d), eps=eps, gain=g, offset=b,
                 outside=bool((args[1] < 0).any() or (args[1] > 1).any()))
        for name, data in results.items():
            lo, hi = data["hull"]
            gl, gh = data["gain"]
            direction = lo > 0 or hi < 0
            error = abs(data["step"]-d)
            issues = dict(miss=not lo <= d <= hi, calibration=not gl <= g <= gh,
                          wrong_sign=direction and data["step"]*d <= 0,
                          flat=level == "flat" and direction, worse=error > abs(d),
                          conflict=data["status"] == "conflict")
            exceptions.extend((i, name, key) for key, value in issues.items() if value)
            digest.update(bytes.fromhex(data["fingerprint"]))
            r[name] = dict(data, dir=direction, mae=error, width=hi-lo, gain_width=gh-gl)
        lo, hi = results[INFLATE]["hull"]
        a, b = results[FULL]["hull"]
        if not (lo <= a <= b <= hi and [lo, hi] == results[FULL]["inflated"]):
            exceptions.append((i, FULL, "baseline"))
        rows.append(r)
        if len(rows) % 144 == 0:
            print("verified", len(rows), "exceptions", len(exceptions), file=sys.stderr, flush=True)
    if len(rows) != 576:
        raise RuntimeError("wrong denominator")
    strong = [r for r in rows if r["level"] not in ("flat", "weak")]
    timing = {mode: {k: summary([r[mode][k] for r in rows])
                     for k in ("seconds", "replay_s", "bytes", "proofs")} for mode in RULES}
    return dict(development_only=True, n=len(rows), warmup_s=cold,
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__),
                aggregate=measure(rows), strong=measure(strong),
                strata={key: {str(val): measure([r for r in rows if r[key] == val])
                             for val in sorted({r[key] for r in rows})}
                        for key in ("level", "m", "eps", "abs_d", "outside")},
                cases={f"m{m}_e{e}": measure([r for r in strong if r["m"] == m and r["eps"] == 2.**e])
                       for m in (4, 8) for e in (-10, -28)},
                violations=exceptions, proof_stream_sha256=digest.hexdigest(),
                measured=timing, peak_working_set_bytes=psutil.Process().memory_info().peak_wset)


if __name__ == "__main__":
    with threadpool_limits(1):
        result = run()
    body = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if sys.argv[1:] == ["--save"]:
        with Path(__file__).with_name("development.json").open("x", encoding="utf8", newline="\n") as out:
            out.write(body)
    print(json.dumps({key: result[key] for key in ("aggregate", "strong", "violations",
                     "peak_working_set_bytes", "measured")}, indent=2))
