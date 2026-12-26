"""E024 sealed replay and independent checks. Never imported by the predictor."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction as F
from io import StringIO
import json
from math import fsum
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodian24 import DEV, RUNTIME, disclosed, sealed, published
from predict24 import METHODS, LIMIT, infer, load_data, output, pack, put
import numpy as np
from audit24 import anonymous, membership
from paired_batch import reveal, verify_batch
from paired_batch.public import directory, encode, inventory, read, require, sha
from paired_relief import LEVELS, witness
from paired_relief.sensor import M
from shape_evidence.outer import _inverse, outer
from shape_evidence.support import CENTERS, ticks, T

NAMES = ("initial", *METHODS)
SIGNED = METHODS
N = 33 * 33
COLS = (12, 20, 8, 24, 4, 28)
Y, X = np.indices((33, 33))
QUARTER = F(1, 4)


def difference(a):
    return a[..., COLS] - a[..., [16]]


def disk_ring(xy):
    x, y = xy
    require((x, y) in CENTERS, "unknown center")
    disk = (X-x)**2 + (Y-y)**2 <= 4
    ring = np.isin(np.maximum(abs(X-x), abs(Y-y)), [13, 14])
    require(disk.sum() == 13 and ring.sum() == 216, "center denominator")
    return disk, ring


def relief(a, disk, ring):
    return F(216*int(a[disk].sum()) - 13*int(a[ring].sum()), 2808*T)


def replay_prediction(raw, codes, initial):
    """Reproduce pre-seal quantities before consulting the true branch."""
    _, cert = output(raw)
    result = infer(codes, initial)
    require(raw == pack(result), "sealed forward replay differs")
    require(outer(codes).rows == result.linked.rows, "E019 scan differs")
    ratios, ranges = anonymous(result, cert)
    return result, ratios, ranges


def thresholds(dh, moved, dc, recovery, cert):
    parts = dict(height=int(dh >= F(1, 50)), motion=int(moved*20 >= N),
                 contrast=int(dc >= F(1, 100)), recovered=int(recovery >= QUARTER))
    actual = int(all(parts.values()))
    passed = None if cert is None else int(cert >= QUARTER)
    return dict(**parts, actual=actual, certified=passed,
                joint=None if passed is None else actual*passed)


def metrics(k, g, level, m, x, z, t, disk, ring, cert):
    v, first, e = x-z, z-t, x-t
    d, d0 = difference(e), difference(first)
    sym, sym0 = (a.reshape(33, 3, 2).sum(-1) for a in (d, d0))
    moved = int(np.count_nonzero(v))
    if level.startswith("null_"):
        require(not moved and cert in (None, 0), "flat false motion or claim")
    for action, target in ((v, -first), (d-d0, -d0)):
        require(((np.minimum(target, 0) <= action) & (action <= np.maximum(0, target))).all(),
                "q=1 damage or overshoot")
    require((abs(x) <= 4*T).all() and (abs(np.diff(x, axis=1)) <= T//4).all(), "height or slope")
    center, truth = (relief(a, disk, ring) for a in (x, t))
    recovery = center / truth
    require(0 <= recovery <= 1 and (cert is None or cert <= recovery), "actual recovery below bound")
    dh = F(int(abs(first).sum()-abs(e).sum()), N*T)
    dc = F(int(abs(d0).sum()-abs(d).sum()), 198*T)
    return dict(case=k, group=g, level=level, method=m, moved=moved,
                mae_m=float(F(int(abs(e).sum()), N*T)), height_gain_m=float(dh),
                contrast_mae_m=float(F(int(abs(d).sum()), 198*T)), contrast_gain_m=float(dc),
                sym_mae_m=float(F(int(abs(sym).sum()), 198*T)),
                truth_m=float(truth), center_m=float(center), center_error_m=float(abs(center-truth)),
                height_worse=int((abs(e) > abs(first)).sum()),
                contrast_worse=int((abs(d) > abs(d0)).sum()),
                sym_worse=int((abs(sym) > abs(sym0)).sum()),
                recovery_num=recovery.numerator, recovery_den=recovery.denominator,
                cert_num=None if cert is None else cert.numerator,
                cert_den=None if cert is None else cert.denominator,
                **thresholds(dh, moved, dc, recovery, cert))


def one(k, record, checked):
    result, ratios, ranges = checked
    maps = result.maps
    g, level = record["group"], record["level"]
    sign = -1 if level.endswith("_pit") else 1
    z, t = ticks(maps["initial"]), ticks(record["truth_m"])
    require((ticks(maps["lower"]) <= t).all() and (t <= ticks(maps["upper"])).all(), "world coverage")
    disk, ring = disk_ring(membership(result, record, ranges))
    require(relief(z, disk, ring) == 0 and sign*relief(t, disk, ring) >= F(80, 64), "signal")
    rows = {}
    prev = abs(t-z)
    for m in NAMES:
        x = ticks(maps[m])
        row = metrics(k, g, level, m, x, z, t, disk, ring, ratios.get(m))
        require((abs(t-x) <= prev).all(), "nested pointwise dominance")
        prev = abs(t-x)
        live = result.branches.get("shift" if m == "shift_fixed" else m)
        row.update(signs=None if not live else len({b.s for b in live}),
                   centers=None if not live else len({(b.x, b.y) for b in live}),
                   branches=None if not live else len(live))
        rows[m] = row
    require(rows["shift_fixed"]["actual"] == rows["soft"]["actual"], "fixed action mismatch")
    return rows


def propagation(case, record, checked):
    result, ratios, ranges = checked
    maps = result.maps
    caps = [{b.key: b.cap() for b in result.branches[k]} for k in ("soft", "holes", "shift")]
    old, holes, new = caps
    sign = -1 if record["level"].endswith("_pit") else 1
    meta = record["metadata"]
    x, y = meta["center_xy"]
    key = sign, x, y
    d0, d1 = meta["shifts_128"]
    start, end = ranges[key]
    row = dict(case=case, group=record["group"], level=record["level"], n_gaps=len(result.gaps),
               sign=sign, cx=x, cy=y, true_s_delta_256=2*sign*(d1-d0),
               min_s_delta_256=start, max_s_delta_256=end,
               n_soft=len(old), n_holes=len(holes), n_shift=len(new),
               cap_soft_256=old[key], cap_holes_256=holes[key], cap_shift_256=new[key])
    for label, a, b in (("holes", old, holes), ("shared", holes, new)):
        require(b.keys() <= a.keys() and all(b[k] <= a[k] for k in b), "branch expansion")
        row[label+"_removed"] = len(a)-len(b)
        row[label+"_reduced"] = sum(b[k] < a[k] for k in b)
    z = ticks(maps["initial"])
    v, u = [ticks(maps[k])-z for k in ("soft", "shift")]
    # Diagnostic only. Separate the slot-union tightening from the common offset.
    middle = min(F(b.s*int(v.ravel()[b.inner].sum()), b.cap()*(T//256))
                 for b in result.branches["holes"] if b.cap())
    require(ratios["soft"] <= middle <= ratios["shift_fixed"], "slot certificate order")
    dv, du = difference(v)//(T//256), difference(u)//(T//256)
    lost = [[int(y), COLS[j], int(dv[y, j]), int(du[y, j])]
            for y, j in np.argwhere(abs(du) < abs(dv))]
    row.update(holes_fixed_num=middle.numerator, holes_fixed_den=middle.denominator,
               increased_points=int((abs(u) > abs(v)).sum()),
               decreased_points=int((abs(u) < abs(v)).sum()),
               increased_contrasts=int((abs(du) > abs(dv)).sum()), decreased_contrasts=len(lost),
               lost_y_x_old_new_256=json.dumps(lost, separators=(",", ":")))
    return row


FLAGS = ("height", "motion", "contrast", "recovered", "actual", "certified", "joint")


def group_result(group, samples):
    require(set(samples) == set(LEVELS) and all(set(v) == set(NAMES) for v in samples.values()),
            "incomplete group")
    row = dict(group=group)
    for m in NAMES:
        for flag in FLAGS:
            vals = [samples[level][m][flag] for level in LEVELS[:4]]
            if flag in ("certified", "joint") and m not in SIGNED:
                require(all(v is None for v in vals), "unsupported center claim")
                row[m+"_"+flag] = None
            else:
                require(all(v in (0, 1) for v in vals), "missing scene flag")
                row[m+"_"+flag] = min(vals)
    return row


PAIRS = (("shift", "soft"), ("shift_fixed", "soft"), ("shift", "shift_fixed"))


def decisions(counts, dev):
    new = counts["shift"]["joint"]
    return dict(h1=None if dev else new >= 48,
                h2=None if dev else new-counts["soft"]["joint"] >= 8,
                h3=None if dev else new-counts["shift_fixed"]["joint"] >= 4)


def paired(groups, m, ref, flag):
    d = [r[m+"_"+flag]-r[ref+"_"+flag] for r in groups]
    return dict(net=sum(d), wins=d.count(1), ties=d.count(0), losses=d.count(-1),
                gained=[r["group"] for r, v in zip(groups, d) if v == 1],
                lost=[r["group"] for r, v in zip(groups, d) if v == -1])


def aggregate(trials, groups, dev):
    n = 4 if dev else 64
    require([row["group"] for row in groups] == list(range(n))
            and len(trials) == n*8*len(NAMES)
            and {(r["group"], r["level"], r["method"]) for r in trials}
            == {(i, level, m) for i in range(n) for level in LEVELS for m in NAMES},
            "incomplete batch")
    counts = {m: {f: None if groups[0][m+"_"+f] is None else sum(g[m+"_"+f] for g in groups)
                  for f in FLAGS} for m in NAMES}
    comparisons = {m+"_minus_"+ref: {f: paired(groups, m, ref, f)
                                      for f in ("actual", "certified", "joint")} for m, ref in PAIRS}
    buckets = defaultdict(list)
    for r in trials:
        level, m = r["level"], r["method"]
        for tag in (level, *level.split("_"), "all"):
            buckets[tag, m].append(r)
        if level in LEVELS[:4]:
            buckets["strong", m].append(r)
    stats = defaultdict(dict)
    for (tag, m), rows in buckets.items():
        size = len(rows)
        means = {k: fsum(r[k] for r in rows)/size for k in
                 ("mae_m", "height_gain_m", "contrast_mae_m", "contrast_gain_m",
                  "sym_mae_m", "center_error_m")}
        totals = {k: None if rows[0][k] is None else sum(r[k] for r in rows)
                  for k in ("moved", "height_worse", "contrast_worse", "sym_worse", *FLAGS)}
        stats[tag][m] = dict(n=size, **means, **totals, fraction_moved=totals["moved"]/(size*N))
    return dict(id="E024", split="development" if dev else "evaluation", n=n, scenes=n*8,
                methods=list(NAMES), center_certificates=list(SIGNED), hard_gate=True,
                points_per_method=n*8*N, contrasts_per_method=n*8*198, symmetric_per_method=n*8*99,
                counts=counts, paired=comparisons, **decisions(counts, dev),
                outcomes=dict(stats))


def evaluate(folder, pin, dev):
    obj, evidence = sealed(folder, dev, pin)
    work, vault = folder / "work", directory(folder / "vault")
    master = DEV if dev else disclosed()
    require(read(vault / "seed.bin", 32) == master, "wrong master")
    verify_batch(vault, work / "images", obj["private"], obj["images"], dev=dev)
    records = reveal(vault, obj["private"], dev=dev)
    hashes = json.loads(read(work / "images/manifest.json", LIMIT))
    seals = json.loads(evidence)["predictions"]
    require(records.keys() == hashes.keys() == seals.keys(), "unpaired prediction")
    trials, groups, diagnostics = [], [], []
    samples, examples = defaultdict(dict), defaultdict(dict)
    boxes = {g: dict(zip(LEVELS, witness(master, g), strict=True)) for g in range(obj["groups"])}
    for i, key in enumerate(sorted(records), start=1):
        codes, z = load_data(work / "images" / (key+".npz"), hashes[key])
        raw = read(work / "output" / (key+".npz"), LIMIT)
        require(sha(raw) == seals[key], "changed sealed prediction")
        checked = replay_prediction(raw, codes, z)
        r = records[key]
        group, level = r["group"], r["level"]
        require(level not in samples[group] and group in range(obj["groups"]), "ambiguous key")
        measured = boxes[group][level]
        _, (lo, hi) = _inverse()(codes)
        require(((lo*M <= measured) & (measured <= hi*M)).all(), "inverse missed a camera box")
        rows = one(key, r, checked)
        diagnostics.append(propagation(key, r, checked))
        samples[group][level] = rows
        trials.extend(rows[m] for m in NAMES)
        examples[group][level] = (z, r["truth_m"], hashes[key])
        if i % 16 == 0:
            print("audited", i, flush=True)
    for g in range(obj["groups"]):
        pairs = examples[g]
        require(set(pairs) == set(LEVELS), "missing counterfactual")
        z, t, _ = pairs["a_pit"]
        for i, level in enumerate(LEVELS):
            a, b, _ = pairs[level]
            require(np.array_equal(a, z) and np.array_equal(b-z, (-1)**i*(t-z)), "pair imbalance")
        require(pairs["null_pit"][2] == pairs["null_hill"][2], "null pair not identical")
        groups.append(group_result(g, samples[g]))
    summary = aggregate(trials, groups, dev)
    require(sealed(folder, dev, pin) == (obj, evidence), "batch changed during scoring")
    summary.update(input_sha256=sha(encode(obj)), job_sha256=obj["job"],
                   commitment_sha256=obj["commitment_sha256"],
                   freeze_sha256=obj["freeze_sha256"], prediction_sha256=pin)
    summary["propagation_totals"] = {k: sum(r[k] for r in diagnostics) for k in (
        "n_gaps", "n_soft", "n_holes", "n_shift", "holes_removed", "holes_reduced", "shared_removed",
        "shared_reduced", "increased_points", "decreased_points", "increased_contrasts", "decreased_contrasts")}
    return trials, groups, diagnostics, summary


def csv_bytes(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        require(row.keys() == rows[0].keys(), "CSV schema drift")
        writer.writerow(row)
    return stream.getvalue().encode("utf-8")


def save(dest, trials, groups, diagnostics, summary):
    files = {"trials.csv": csv_bytes(trials), "groups.csv": csv_bytes(groups),
             "propagation.csv": csv_bytes(diagnostics), "summary.json": encode(summary)}
    manifest = encode(dict(schema="E024.scores.1", split=summary["split"],
                           commitment_sha256=summary["commitment_sha256"],
                           job_sha256=summary["job_sha256"], freeze_sha256=summary["freeze_sha256"],
                           input_sha256=summary["input_sha256"],
                           prediction_sha256=summary["prediction_sha256"],
                           files={k: sha(v) for k, v in files.items()}))
    for name, data in files.items():
        put(dest / name, data)
    require({p.name for p in directory(dest).iterdir()} <=
            {*files, "manifest.json", "manifest.json.part"}, "unexpected scores")
    put(dest / "manifest.json", manifest)
    inventory(dest, [*files, "manifest.json"])
    return sha(manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("split", choices=("dev", "formal", "replay"))
    p.add_argument("pin")
    p.add_argument("--published", default="")
    args = p.parse_args()
    if args.split == "formal":
        published(args.published, 4)
    else:
        require(not args.published, "offline mode")
    path = RUNTIME / args.split
    trials, groups, diagnostics, summary = evaluate(path, args.pin, args.split == "dev")
    digest = save(path / "scores", trials, groups, diagnostics, summary)
    print("scores", digest, "summary", sha(encode(summary)))
    for name in SIGNED:
        print(name, summary["counts"][name])
    print("H1", summary["h1"], "H2", summary["h2"], "H3", summary["h3"])
