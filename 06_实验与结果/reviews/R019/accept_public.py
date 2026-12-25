"""Independent 40-block audit of a separately authorized public E009 export.

No generator, solver, custody, prediction, verifier, or formal scoring imports.
The input is a five-file byte mapping plus three externally supplied commitments.
"""
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from math import fsum, isfinite, sqrt
import re

if __name__ == "__main__":
    import os
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

from inference import rates
from snapshot import FREEZE

BASE = ("block", "angle", "diameter", "changed")
FACTORS = ("T", "A", "H")
KINDS = ("P", "M", "F")
STEPS = (25, 100)
SWITCHES = tuple(product((0, 1), repeat=3))
ARMS = [(r, *f) for r in ("gs", "pull") for f in SWITCHES]
ARMS += [("none", 1, a, h) for a, h in product((0, 1), repeat=2)]
METRICS = ("L", "J", "abs_P", "abs_M", "abs_F", "MAE", "paint", "B", "mae_P", "mae_M", "mae_F")
LEVELS = ("default", "marginal", "interaction_T", "interaction_A", "interaction_H")
STAT = [mode+"_"+m for mode in LEVELS for m in METRICS]
COVER = ("coverage", "rim", "floor")
META = set(BASE+COVER)
COLS = {
    "jobs.csv": set(BASE+("world", "id", "job_sha", "pack_sha", "start_sha", "setup_ns",
                           "peak_bytes", "position", "shard")),
    "cells.csv": META | set(FACTORS+("renderer", "step")+METRICS) | {
        name+"_"+world for name in ("status", "fit_ns", "own", "truth", "pred", "e")
        for world in KINDS},
    "contrasts.csv": META | set(FACTORS+("step", "rms")+METRICS),
    "blocks.csv": set(STAT) | {"block", "complete", "wins", "success", "failure"},
}
SIZE = {"jobs.csv": 960, "cells.csv": 12800, "contrasts.csv": 5120, "blocks.csv": 40}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def is_hash(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def integer(x):
    y = int(x)
    require(str(y) == x, "integer field is not canonical")
    return y


def number(x):
    value = float(x)
    require(isfinite(value), "non-finite measurement")
    return value


def mean(values):
    seq = list(values)
    return None if None in seq else fsum(seq)/len(seq)


def exact(row, key, expected):
    require((row[key] == "" if expected is None else number(row[key]) == expected),
            f"derived field mismatch: {key}")


def close(x, y, name, atol=3.e-12):
    require(type(x) in (int, float) and isfinite(x) and abs(x-y) <= atol, name)


def sub(a, b):
    return a-b if a is not None and b is not None else None


def key(row):
    return tuple(integer(row[k]) for k in BASE)


def parse_csv(name, data):
    reader = csv.DictReader(StringIO(data.decode("utf-8"), newline=""), strict=True)
    require(reader.fieldnames is not None and len(reader.fieldnames) == len(COLS[name])
            and set(reader.fieldnames) == COLS[name], "schema error in "+name)
    rows = list(reader)
    require(len(rows) == SIZE[name] and all(None not in row and None not in row.values()
                                          for row in rows), "row error in "+name)
    return iter(rows)


def jobs(records):
    total, peak = 0, 0
    seen = {name: set() for name in ("id", "job_sha", "pack_sha")}
    by_position = {}
    for b, angle, diameter, changed, world in product(range(40), (4, 16), (8, 12), (0, 1), KINDS):
        r = next(records)
        require(key(r) == (b, angle, diameter, changed) and r["world"] == world, "job identity")
        for name in seen:
            require(is_hash(r[name]) and r[name] not in seen[name], "duplicate or malformed job digest")
            seen[name].add(r[name])
        require(is_hash(r["start_sha"]), "invalid initialization reference")
        pos, shard = integer(r["position"]), integer(r["shard"])
        require(0 <= pos < 960 and pos not in by_position and shard == pos % 2, "order or shard")
        by_position[pos] = r["id"]
        setup, memory = integer(r["setup_ns"]), integer(r["peak_bytes"])
        require(min(setup, memory) > 0, "setup/peak")
        total += setup
        peak = max(peak, memory)
    require([by_position[i] for i in range(960)] == sorted(seen["id"]), "blind order")
    return total, peak


def raw_cell(row, reference, status, arm, controls):
    values, pred, mae = {}, {}, {}
    renderer, t, a, h = arm
    for world in KINDS:
        state, ns = row["status_"+world], integer(row["fit_ns_"+world])
        require(state in ("ok", "numeric") and ns > 0, "invalid trajectory")
        require(status.setdefault((arm, world), (state, ns)) == (state, ns), "checkpoint conflict")
        exact(row, "own_"+world, int(state == "ok"))
        truth = number(row["truth_"+world])
        require(reference.setdefault(world, truth) == truth, "inconsistent within-block truth")
        if state == "ok":
            p, loss = number(row["pred_"+world]), number(row["mae_"+world])
            require(abs(p) <= 6 and 0 <= loss and abs(p-truth) <= 2304*loss+1.e-10,
                    "violates height cap or median / MAE inequality")
            if renderer == "none" and h == 0:
                require(controls.setdefault(world, (p, loss)) == (p, loss), "H=0 control changed")
        else:
            require(not row["pred_"+world] and not row["mae_"+world], "numeric not empty")
            p = loss = None
        pred[world], mae[world] = p, loss
        err = sub(p, truth)
        exact(row, "e_"+world, err)
        values["abs_"+world] = None if err is None else abs(err)
        values["mae_"+world] = loss
    require(reference["M"] == reference["F"], "M and F must share background truth")
    p, m, f = (sub(pred[x], reference[x]) for x in KINDS)
    values["L"] = None if None in (p, m) else abs(p-m)
    values["paint"] = None if None in (m, f) else abs(m-f)
    values["B"] = None if None in (p, m) else (abs(p)+abs(m)-abs(p-m))/2
    values["J"] = mean(values["abs_"+x] for x in KINDS)
    values["MAE"] = mean(mae.values())
    for k, v in values.items():
        exact(row, k, v)
    return values, pred


def pair_cell(row, left, right):
    # Inputs ordered pull and gs. Deltas are recomputed, not read back as ground truth.
    x, y = left[0], right[0]
    delta = {m: sub(x[m], y[m]) for m in METRICS}
    for field, v in delta.items():
        exact(row, field, v)
    if delta["MAE"] is None:
        exact(row, "rms", None)
    else:
        rms = number(row["rms"])
        mae_bound = sqrt(fsum(delta["mae_"+w]**2 for w in KINDS)/3)
        # Rim and floor are disjoint; median is 1-Lipschitz in the sup norm.
        depth_bound = sqrt(fsum((left[1][w]-right[1][w])**2 for w in KINDS)/(2*3*2304))
        require(0 <= rms <= 6 and rms+1.e-10 >= max(mae_bound, depth_bound), "RMS infeasible")
    return delta


def block_check(index, row, complete, primary):
    require(len(primary) == 64 and integer(row["block"]) == index, "incomplete block")
    default = [values for f, values in primary if f == (1, 0, 1)]
    wins = sum(d["L"] is not None and d["L"] > 0 for d in default)
    reasons = ([] if complete else ["coverage_or_numeric"])+([] if wins >= 6 else ["L_wins"])
    fields = {}
    thresholds = {"L": .02, "J": .01, "abs_P": -.01, "abs_M": -.01, "abs_F": -.01, "MAE": -.01}
    for name, records in (("default", default), ("marginal", [d for _, d in primary])):
        for field in METRICS:
            value = mean(d[field] for d in records)
            label = name+"_"+field
            fields[label] = value
            if field in thresholds and (value is None or value < thresholds[field]):
                reasons.append(label)
    for j, flag in enumerate(FACTORS):
        for m in METRICS:
            on, off = (mean(d[m] for f, d in primary if f[j] == state) for state in (1, 0))
            fields["interaction_"+flag+"_"+m] = sub(on, off)
    for k, v in fields.items():
        exact(row, k, v)
    require((integer(row["complete"]), integer(row["wins"]), integer(row["success"]), row["failure"])
            == (int(complete), wins, int(not reasons), "|".join(reasons)), "block gate mismatch")
    return fields, int(not reasons)


def evaluate(tables):
    total, peak = jobs(tables["jobs.csv"])
    output, failed, complete_count = [], [], 0
    numeric, times, control_numeric = 0, 0, 0
    for b in range(40):
        truth, primary, complete = {}, [], True
        for angle, diameter, changed in product((4, 16), (8, 12), (0, 1)):
            coords = (b, angle, diameter, changed)
            reference = truth.setdefault(diameter, {})
            raw, status, controls, all_rows = {}, {}, {}, []
            for arm, step in product(ARMS, STEPS):
                row = next(tables["cells.csv"])
                require(key(row) == coords and row["renderer"] == arm[0] and integer(row["step"]) == step
                        and tuple(integer(row[f]) for f in FACTORS) == arm[1:], "cell identity")
                raw[arm, step] = raw_cell(row, reference, status, arm, controls)
                all_rows.append(row)
            times += sum(ns for state, ns in status.values())
            failures = [k for k, (state, _) in status.items() if state != "ok"]
            numeric += len(failures)
            control_numeric += sum(a[0] == "none" and a[-1] == 0 for a, _ in failures)
            complete &= not failures
            for flags, step in product(SWITCHES, STEPS):
                row = next(tables["contrasts.csv"])
                require(key(row) == coords and integer(row["step"]) == step and
                        tuple(integer(row[k]) for k in FACTORS) == flags, "contrast identity")
                delta = pair_cell(row, raw[("pull", *flags), step], raw[("gs", *flags), step])
                if step == 100:
                    primary.append((flags, delta))
                all_rows.append(row)
            for row in all_rows:
                for name in COVER:
                    exact(row, name, int(not failures))
        complete_count += int(complete)
        scores, success = block_check(b, next(tables["blocks.csv"]), complete, primary)
        if not success:
            failed.append(b)
        output.append(scores)
    receipt = dict(jobs=960, signed_arms=19200, numeric_failures=numeric,
                   max_worker_bytes=peak, sum_fit_seconds=times/1.e9, sum_setup_seconds=total/1.e9)
    return output, failed, complete_count, receipt, control_numeric


def summary_checks(summary, scores, failed, complete, receipt):
    k = 40-len(failed)
    required = {"units", "successes", "complete", "fraction", "confirmation", "paired", "bootstrap",
                "continuous_status", "receipt", "files"}
    require(set(summary) == required, "summary fields")
    require((summary["units"], summary["successes"], summary["complete"], summary["fraction"])
            == (40, k, complete, k/40), "aggregate counts")
    require(summary["receipt"] == receipt, "receipt not reproduced from tables and commitments")
    expected = rates(k)
    actual = summary["confirmation"]
    require(set(actual) == set(expected) and actual["reject"] is expected["reject"], "test decision")
    for field in ("finite_p", "iid_reference_p"):
        require(actual[field] == expected[field], field)
    for field in ("finite_interval", "iid_reference_interval"):
        for x, y in zip(actual[field], expected[field], strict=True):
            close(x, y, field, 2.e-12 if field.startswith("iid_") else 2.e-15)
    if complete < 40:
        require(summary["continuous_status"] == "incomplete: no complete-case inference" and
                summary["bootstrap"] is None and summary["paired"] == {}, "complete-case reporting")
        return
    require(summary["continuous_status"] == "complete" and
            summary["bootstrap"] == dict(replicates=10000, unit="block", method="percentile"),
            "unregistered bootstrap")
    require(set(summary["paired"]) == set(STAT), "descriptive fields")
    # Convert the common sequence into multiplicities, rather than copying score rows.
    rng = np.random.Generator(np.random.PCG64(3))
    ids = rng.integers(0, 40, size=400000)
    bins = ids+40*np.repeat(np.arange(10000), 40)
    weights = np.bincount(bins, minlength=400000).reshape(10000, 40)
    for name in STAT:
        values = [row[name] for row in scores]
        item = summary["paired"][name]
        require(set(item) == {"mean", "minimum", "minimum_block", "maximum", "interval"}, name)
        close(item["mean"], fsum(values)/40, name)
        require((item["minimum"], item["maximum"], item["minimum_block"])
                == (min(values), max(values), values.index(min(values))), "extrema "+name)
        draws = np.sort((weights@np.array(values))/40)
        require(len(item["interval"]) == 2, "interval arity")
        for calc, q in zip(item["interval"], (.025, .975), strict=True):
            x = q*9999
            j = int(x)
            close(calc, draws[j]*(1-x+j)+draws[j+1]*(x-j), "paired quantile "+name)


def review(files, summary_sha, input_release, prediction_root):
    """Audit a specifically released five-file export. Does not locate any experiment files."""
    require(set(files) == set(COLS) | {"summary.json"}, "expected four tables and one summary")
    require(all(is_hash(h) for h in (summary_sha, input_release, prediction_root)), "external bindings")
    raw = files["summary.json"]
    require(digest(raw) == summary_sha, "summary mismatch")
    summary = json.loads(raw)
    require(json.dumps(summary, ensure_ascii=True, allow_nan=False, sort_keys=True,
                       separators=(",", ":")).encode("ascii") == raw, "summary byte format")
    expected_files = {name: dict(rows=SIZE[name], sha256=digest(files[name])) for name in COLS}
    require(summary["files"] == expected_files, "table commitments")
    scores, failed, complete, resources, negative = evaluate(
        {name: parse_csv(name, files[name]) for name in COLS})
    receipt = dict(study="E009", phase="formal", freeze=FREEZE, input_release=input_release,
                   prediction_root=prediction_root, **resources)
    summary_checks(summary, scores, failed, complete, receipt)
    return dict(scope="released-table arithmetic only", passed_blocks=40-len(failed),
                rejected_blocks=failed, complete=complete, confirmation=rates(40-len(failed)),
                control_numeric_requires_review=negative,
                recomputed_continuous_fields=55 if complete == 40 else 0, resources=resources)


def main():
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(description="Review a separately released public copy only")
    ap.add_argument("--public-export", type=Path, required=True)
    ap.add_argument("--summary-sha", required=True)
    ap.add_argument("--input-release", required=True)
    ap.add_argument("--prediction-root", required=True)
    args = ap.parse_args()
    root = args.public_export.resolve(strict=True)
    require(root.is_dir() and not ({"runs", "private", "signing", "inbox", "pred"} &
                                   {x.casefold() for x in root.parts}), "use a public export")
    files = {}
    for name in [*COLS, "summary.json"]:
        path = root/name
        require(path.is_file() and path.resolve(strict=True) == path, "regular export files required")
        files[name] = path.read_bytes()
    print(json.dumps(review(files, args.summary_sha, args.input_release, args.prediction_root), indent=2))


if __name__ == "__main__":
    main()
