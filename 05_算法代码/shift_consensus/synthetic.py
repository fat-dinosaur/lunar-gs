"""Deterministic station-list tests. No input files or images."""
from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from consensus import fit_consensus, support_count


BASE = Path(__file__).resolve().parent
SEEDS = {"develop": 3, "verify": 9}
IDENTIFIED = ("constant", "trend", "jitter", "forced", "missing", "copies", "distractors",
              "partial_alias")
AMBIGUOUS = ("periodic", "two_slopes", "narrow")
FAILURES = ("split", "lost_peak", "over_jitter")
MODES = IDENTIFIED + AMBIGUOUS + FAILURES
METHODS = ("median", "maximum", "bounded", "unmerged")
DOMAIN = (1000, 5000)
GRID = np.linspace(-1., 1., 4001)
REPEATS = 12
LIMIT = 0.25


def simulate(seed, mode, replicate):
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence(seed, spawn_key=(MODES.index(mode), replicate))))
    n = 15
    b = rng.uniform(-1., 1.)
    d = 0. if mode == "constant" else rng.choice([-1., 1.])*rng.uniform(0.5, 1.3)
    lines = np.rint(np.linspace(*DOMAIN, n)).astype(int)
    if mode == "narrow":
        lines = np.rint(np.linspace(2960, 3040, n)).astype(int)
    xy = np.column_stack((32.*np.arange(n), rng.uniform(-4., 4., n)))
    jitter = rng.uniform(-0.07, 0.07, len(GRID))
    if mode in ("constant", "trend", "narrow"):
        jitter *= 0.
    if mode == "over_jitter":
        jitter = 0.37*(-1.)**np.arange(len(GRID))
    x = (lines-3000.)/2000.
    actual = b+d*x+jitter[lines-DOMAIN[0]]
    q, score = (np.full((n, 3), np.nan) for _ in range(2))
    q[:, 0] = actual+rng.uniform(-0.04, 0.04, n)
    score[:, 0] = rng.uniform(0.55, 0.74, n)
    order = rng.permutation(n)
    if mode in ("forced", "copies", "missing", "split", "lost_peak"):
        count = {"missing": 2, "split": 7, "lost_peak": 15}.get(mode, 3)
        wrong = order[:count]
        if mode == "missing":
            q[wrong, 0] = score[wrong, 0] = np.nan
        else:
            q[wrong, 0] += 13.
            score[wrong, 0] = 0.94
        if mode == "copies":
            # Exact duplicates and nearby windows of the same failed sites.
            add = np.repeat(wrong, 8)
            lines = np.r_[lines, lines[add]]
            q = np.vstack((q, q[add]))
            score = np.vstack((score, score[add]))
            delta = rng.uniform(-2., 2., (len(add), 2))
            delta[::4] = 0.
            xy = np.vstack((xy, xy[add]+delta))
    if mode == "distractors":
        q[:, 1:] = q[:, 0:1]+rng.choice([-1., 1.], (n, 2))*rng.uniform(3., 14., (n, 2))
        score[:, 1:] = rng.uniform(0.78, 1., (n, 2))
    if mode in ("periodic", "partial_alias"):
        ids = order[:11] if mode == "partial_alias" else order
        q[ids, 1] = q[ids, 0]+13.
        score[ids, 1] = 0.96
    if mode == "two_slopes":
        q[:, 1] = q[:, 0]+0.05-np.sign(d)*1.4*x
        score[:, 1] = 0.93
    shuffle = np.argsort(rng.random(q.shape), axis=1)
    args = (np.take_along_axis(q, shuffle, axis=1),
            np.take_along_axis(score, shuffle, axis=1), lines, xy)
    config = dict(line_range=DOMAIN, max_abs=20., max_drift=0. if mode == "constant" else 2.,
                  max_bad=3, min_groups=5, separation=8., localization=0.04, jitter=0.07,
                  limit=LIMIT)
    return args, config, (b, d, jitter)


def methods(args, config):
    q, scores, lines, xy = args
    good = np.isfinite(scores).any(axis=1)
    best = np.nanargmax(scores[good], axis=1)
    top = q[good][np.arange(len(best)), best]
    baseline = dict(offset_px=float(np.median(top)), slope=0.)
    result = fit_consensus(*args, **config)
    assert result["groups"] == 15
    individual = np.column_stack((np.arange(len(lines)), np.zeros(len(lines))))
    raw = fit_consensus(q, scores, lines, individual, **dict(config, separation=0.))
    return result, dict(median=baseline, maximum=result["max_consensus"],
                        bounded=result if result["accepted"] else None,
                        unmerged=raw if raw["accepted"] else None)


def errors(solution, truth):
    if solution is None:
        return None
    b, d, jitter = truth
    error = solution["offset_px"]-b+(2000.*solution["slope"]-d)*GRID
    return [float(np.abs(error[[0, -1]]).max()), float(np.abs(error-jitter).max())]


def trial(seed, mode, rep):
    args, config, truth = simulate(seed, mode, rep)
    result, estimates = methods(args, config)
    b, d, jitter = truth
    support = support_count(result, b, d/2000.)
    covered = support >= result["required_support"]
    metrics = {k: errors(v, truth) for k, v in estimates.items()}
    record = dict(status=result["reason"], support=result["max_support"], covered=covered,
                  errors=metrics)
    if result["accepted"]:
        radius = result["worst_error"]
        record.update(radius=radius, escape=result["min_bad_for_escape"],
                      violation=bool(metrics["bounded"][0] > radius+1.e-9 or
                                     metrics["bounded"][1] > radius+0.07+1.e-9))
        assert result["support"] >= result["required_support"]
    if len(result["vertices_bd"]):
        record["diameter"] = result["diameter"]
    if mode == "periodic":
        # Identical input bytes and estimator output, alternate true intercept.
        record["other_covered"] = support_count(result, b+13., d/2000.) >= result["required_support"]
        record["other_errors"] = {k: errors(v, (b+13., d, jitter))
                                  for k, v in estimates.items()}
    return record


def stats(records, alternate=False):
    metrics = "other_errors" if alternate else "errors"
    out = dict(n=len(records), covered=sum(r["other_covered" if alternate else "covered"]
                                            for r in records),
               violations=sum(r.get("violation", False) for r in records))
    for name in METHODS:
        subset = [r[metrics][name] for r in records if r[metrics][name] is not None]
        info = dict(accepted=len(subset), over=sum(w[0] > LIMIT for w in subset))
        if subset:
            v = np.array(subset)
            info.update(mean=float(v[:, 0].mean()), worst=float(v[:, 0].max()),
                        instantaneous=float(v[:, 1].max()))
        out[name] = info
    shared = [r[metrics] for r in records if r[metrics]["bounded"] and r[metrics]["maximum"]]
    out["common"] = len(shared)
    if shared:
        out["paired_mean"] = {k: float(np.mean([v[k][0] for v in shared]))
                              for k in ("maximum", "bounded")}
    return out


def digest():
    files = ("PROTOCOL.md", "consensus.py", "synthetic.py", "__init__.py")
    return {f: hashlib.sha256((BASE/f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in files}


def evaluate(stage):
    seed = SEEDS[stage]
    records = {mode: [trial(seed, mode, rep) for rep in range(REPEATS)] for mode in MODES}
    totals = {k: stats(v) for k, v in records.items()}
    totals["periodic_alt"] = stats(records["periodic"], alternate=True)
    positive = stats([row for m in IDENTIFIED for row in records[m]])
    negative = stats([row for m in AMBIGUOUS for row in records[m]])
    decision = bool(positive["bounded"]["accepted"] >= 0.8*positive["n"] and
                    positive["bounded"]["over"] == 0 and positive["violations"] == 0 and
                    positive["covered"] == positive["n"] and negative["covered"] == negative["n"]
                    and totals["periodic_alt"]["covered"] == REPEATS and
                    negative["bounded"]["accepted"] == 0 and
                    totals["split"]["bounded"]["accepted"] == 0)
    return dict(seed=seed, stage=stage, totals=totals, positive=positive, negative=negative,
                decision=decision, records=records, sha256_lf=digest())


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    elif isinstance(a, float):
        assert math.isclose(a, b, abs_tol=1.e-9, rel_tol=0.)
    else:
        assert a == b


def main():
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*SEEDS, "replay"))
    stage = parser.parse_args().stage
    if stage == "replay":
        for task in SEEDS:
            old = json.loads((BASE/(task+".json")).read_text(encoding="utf-8"))
            old.pop("runtime")
            compare(old, evaluate(task))
            print(task, "OK")
        return
    path = BASE/(stage+".json")
    if path.exists():
        parser.error("output exists")
    if stage == "verify":
        old = json.loads((BASE/"develop.json").read_text(encoding="utf-8"))
        if old["sha256_lf"] != digest():
            parser.error("sources changed after development")
    start = perf_counter()
    result = evaluate(stage)
    result["runtime"] = dict(numpy=np.__version__, scipy=scipy.__version__,
                             seconds=perf_counter()-start)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write("{\n")
        for k, v in result.items():
            if k == "records":
                f.write('  "records": {\n')
                for name, rows in v.items():
                    f.write('    "' + name + '": [\n')
                    f.write(",\n".join("      "+json.dumps(r, allow_nan=False) for r in rows))
                    f.write("\n    ]"+("," if name != MODES[-1] else "")+"\n")
                f.write("  },\n")
            else:
                f.write('  "' + k + '": ' + json.dumps(v, allow_nan=False, indent=2))
                f.write((",\n" if k != "runtime" else "\n"))
        f.write("}\n")
    for key in ("positive", "negative", "decision", "runtime"):
        print(key, result[key])


if __name__ == "__main__":
    main()
