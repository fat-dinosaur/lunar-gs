"""R108. Public groups only, no arguments selecting seeds, groups, or input files."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import platform
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import audit as a
import numpy as np
import scipy

# The subject generates candidate receipts and supplies the comparison values only.
sys.path[:0] = [str(ROOT/"04_月球数据"), str(ROOT/"05_算法代码")]
import relief_fission as rf
import guarded_detail as subject
from guarded_detail import operators as op

BASELINE = ROOT/"06_实验与结果/replication/E025/development.csv"
NAMES = a.FIXED+a.UPDATED
SEED = bytes(range(32))
REGIMES = ("nominal", "stress")
FAMILIES = ("smooth", "crater", "rim", "rough")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def encode(v):
    return (json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def receipt(outputs, notes):
    h = sha256(encode(notes))
    for k in sorted(outputs):
        h.update(k.encode("ascii")+b"\0")
        h.update(outputs[k].tobytes())
    return h.hexdigest()


def frames(groups):
    for i in groups:
        samples = rf.generate(SEED, i)
        check([(r["family"], r["regime"]) for r in samples] ==
              [(f, r) for f in FAMILIES for r in REGIMES], "scene identity")
        for x, t in zip(samples[::2], samples[1::2]):
            check(all(np.array_equal(x[k], t[k]) for k in ("x", "zeta")), "regime pair")
        for r in samples:
            yield (i, r["family"], r["regime"]), r


def compare_operators(y, z, b, out, truth, report, peaks):
    def diff(name, u, v, tol=1e-10):
        check(np.shape(u) == np.shape(v), name+" shape")
        x = float(np.max(abs(u-v)))
        check(x <= tol, f"{name} {x}")
        peaks[name] = max(peaks.get(name, 0.), x)

    check(report["window"] == subject.window(y), "calibration endpoints")
    diff("project", a.project(y), op.remove(y))
    diff("nominal", a.nominal(z), op.factor(z))
    diff("pressure", a.pressure(z), op.stress(z))
    diff("corrected", a.corrected(z), op.other(z))
    maps = np.stack([out[m] for m in NAMES])
    diff("dual", a.dual(maps), op.dual(maps))
    loss = a.losses(maps-truth)
    diff("loss", loss, op.metrics(maps-truth))

    # This separate comparison catches latent changes even if every candidate stops.
    left = a.split(y, z, b)
    right = subject.split(y, z, out["plane"])
    for k, u, v in zip(("directions", "single", "untaxed", "paired", "full", "restricted"),
                       left, right, strict=True):
        diff(k, u, v, a.MAP_ATOL if k == "directions" else a.LB_ATOL)
    h = a.dual(left[0])
    u0, u1, corr = a.nominal(h), a.pressure(h), a.corrected(h)
    spectrum = ((u0@a._R.T)**2).sum(axis=-2)
    for t, v in zip((0., .25, .5, .75, 1.), a._variances(spectrum, [0., .25, .5, .75, 1.])):
        # Direct sum of two independent noise terms, no quadratic coefficients.
        field = (1-t)*u0**2+t*u1**2+((1-t)*u0+t*corr)**2
        diff("variance", v, field.sum(axis=(-2, -1)))
    return loss


def original_table(samples):
    old = list(csv.DictReader(StringIO(BASELINE.read_text(encoding="utf-8-sig"))))
    expected = {(r["regime"], r["method"]): r for r in old}
    check(len(old) == len(expected) == 28, "development table keys")
    tallies = {}
    for regime in REGIMES:
        rows = [v for k, v in samples.items() if k[2] == regime]
        totals = {}
        for i, m in enumerate(NAMES):
            ref = expected[regime, m]
            deltas = np.array([v[1]-v[i] for v in rows])
            labels = "".join("+" if x > 1e-8 else "-" if x < -1e-8 else "." for x in deltas.min(1))
            mean = np.array([v[i] for v in rows]).mean(axis=0).round(4)
            check(labels == ref["by_scene"] and labels.count("+") == int(ref["both_lower"])
                  and labels.count("-") == int(ref["either_higher"])
                  and tuple(mean) == (float(ref["height_mse_m2"]), float(ref["disc_mse_m2"])),
                  f"transcription drift {m} {regime}")
            totals[m] = [labels.count("+"), labels.count("-")]
        tallies[regime] = totals
    return tallies


def review():
    samples, trail, hashes = {}, [], {}
    worst, peaks = Counter(), {}
    cases = Counter()
    min_margin, min_gap = float("inf"), float("inf")
    stats = {r: {m: Counter(active=0, lb_above_gain=0, worsened=0) for m in a.UPDATED} for r in REGIMES}
    for key, scene in frames(range(4)):
        g, family, regime = key
        y, z, truth = (scene[k] for k in ("y", "zeta", "x"))
        before = sha256(y.tobytes()+z.tobytes()).hexdigest()
        outputs, notes = subject.predict(y, z)
        signature = receipt(outputs, notes)
        report = a.inspect(y, z, outputs, notes)
        b = a.plane(y)
        loss = compare_operators(y, z, b, outputs, truth, report, peaks)
        check(before == sha256(y.tobytes()+z.tobytes()).hexdigest(), "modified input")
        check(receipt(outputs, notes) == signature, "changed receipt")
        samples[key] = loss
        hashes[key] = before, signature
        left, right = report["window"]
        data = dict(group=g, family=family, regime=regime, input_sha256=before, receipt_sha256=signature,
                    left=left, right=right, contains_endpoint=int(left <= REGIMES.index(regime) <= right))
        worst["map_error"] = max(worst["map_error"], max(report["fixed"].values()))
        for m in a.UPDATED:
            r = report["choices"][m]
            gain = loss[1]-loss[NAMES.index(m)]
            note = notes[m]
            lb = np.asarray(note["lb"])
            cases[r["corner"]] += 1
            active = bool(any(note["weights"]))
            stats[regime][m].update(active=int(active), lb_above_gain=int(np.min(gain-lb) < -1e-10),
                                    worsened=int(gain.min() < -1e-8))
            for field in ("map_error", "lb_error", "weight_error"):
                worst[field] = max(worst[field], r[field])
            min_margin = min(min_margin, abs(r["optimum"]-a.CUT))
            if active:
                min_gap = min(min_gap, r["gap"])
            if m in ("calibrated", "control"):
                for j, label in enumerate(("height", "chord")):
                    data[m+"_"+label+"_gain_m2"] = float(gain[j])
                    data[m+"_"+label+"_lb_m2"] = float(lb[j])
        trail.append(data)
    check(len(trail) == len(hashes) == 32, "scene count")
    table = original_table(samples)
    # Fresh copies and reversed group order. No external reference files.
    for key, scene in frames(reversed(range(4))):
        y, z = scene["y"], scene["zeta"]
        check(hashes.pop(key) == (sha256(y.tobytes()+z.tobytes()).hexdigest(),
                                  receipt(*subject.predict(y, z))), "repeat drift")
    check(not hashes, "incomplete repeat")
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, list(trail[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(trail)
    pairs = buf.getvalue().encode("ascii")
    deps = [a, op, subject, subject.window, rf, rf.factor, rf.private]
    sources = [Path(sys.modules[x.__module__].__file__ if hasattr(x, "__module__") else x.__file__)
               for x in deps]
    sources += [ROOT/"05_算法代码/paired_innovation/__init__.py", BASELINE, HERE/"development.py"]
    summary = dict(development_only=True, scenes=len(trail), same_digest_on_replay=32,
                   files={p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sources},
                   environment=dict(python=platform.python_version(), numpy=np.__version__,
                                    scipy=scipy.__version__, system=platform.system()),
                   pairs_sha256=sha256(pairs).hexdigest(), maxima=dict(worst), operator_maxima=peaks,
                   cutoff_margin=min_margin, minimum_active_ray_gap=min_gap, optimizer=cases,
                   inside={r:sum(x["contains_endpoint"] for x in trail if x["regime"] == r) for r in REGIMES},
                   matched_table_rows=28, lower_and_worse=table, methods=stats, tail_bound=a.TAIL,
                   tent_radii=[a.tent_radius(s) for s in a.SIGMA])
    return {"pairs.csv": pairs, "evidence.json": (json.dumps(summary, sort_keys=True, indent=2,
                                                           allow_nan=False)+"\n").encode()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--save", action="store_true", help="write absent development evidence only")
    args = p.parse_args()
    for name, data in review().items():
        dest = HERE/name
        if args.save and not dest.exists():
            with dest.open("xb") as f:
                f.write(data)
        check(dest.read_bytes() == data, "development evidence mismatch "+name)
        print(name, sha256(data).hexdigest())
