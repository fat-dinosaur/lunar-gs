"""E019 sealed replay and independent checks. Never imported by the predictor."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction as F
from functools import lru_cache
from io import StringIO
import json
from math import fsum
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodian19 import DEV, RUNTIME, disclosed, sealed
from predict19 import METHODS, LIMIT, infer, load_data, output, pack, put
import numpy as np
from guarded_relief import verify_optimum
from paired_batch import reveal, verify_batch
from paired_batch.public import directory, encode, inventory, read, require, sha
from paired_relief import LEVELS
from shape_continuum.audit import check as independent_closure
from shape_evidence.audit import _fields
from shape_evidence.support import CENTERS, SIGNS, PARAMS, ticks, T, U

NAMES = ("initial", *METHODS)
SIGNED = ("soft", "trend", "registered")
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


@lru_cache(maxsize=1)
def fields():
    # Independent dense enumeration at a common origin. Outside [-12,12]^2
    # every registered residual vanishes, so only a translated cutout is needed.
    f, _ = _fields(16, 16)
    require(not f[:, np.maximum(abs(X-16), abs(Y-16)) > 12].any(), "template extent")
    require(f.min() == 0 and f.max() <= 144, "field bounds")
    out = f[:, 4:29, 4:29].copy()
    out.flags.writeable = False
    return out


def extrema(cx, cy, block):
    vals = np.zeros((len(block), 33, 33), dtype=np.int16)
    vals[:, cy-12:cy+13, cx-12:cx+13] = block
    d = difference(vals)
    disk, _ = disk_ring((cx, cy))
    bounds = vals.min(0), vals.max(0), d.min(0), d.max(0)
    return bounds, int(vals[:, disk].sum(1).max())*U


@lru_cache(maxsize=25)
def all_templates(cx, cy):
    # Geometry alone. No data or previous scene selection in this cache.
    return extrema(cx, cy, fields())


def finite_check(z, a, b, support):
    """Enumerate both signs of every template on the shared interval hull."""
    f = fields()
    caps, bounds = {}, []
    table = np.ascontiguousarray(f.transpose(1, 2, 0), dtype=np.uint8)
    for i, sign in enumerate((-1, 1)):
        p, q = (a-z, b-z) if sign == 1 else (z-b, z-a)
        for k, (cx, cy) in enumerate(CENTERS):
            region = np.s_[cy-12:cy+13, cx-12:cx+13]
            outside = np.maximum(abs(X-cx), abs(Y-cy)) > 12
            keep = np.zeros(len(f), dtype=bool)
            if (p[outside] <= 0).all() and (q >= 0).all():
                # Integer ceil/floor. Clip only on the outside of the template
                # range, retaining 145 as the sentinel for an impossible minimum.
                lo = np.clip(-((-p[region])//U), 0, 145).astype(np.uint8)
                hi = np.minimum(q[region]//U, 144).astype(np.uint8)
                keep.fill(True)
                if (lo > hi).any():
                    keep.fill(False)
                else:
                    lower, upper = lo > 0, hi < 144
                    keep &= (table[lower] >= lo[lower, None]).all(axis=0)
                    if keep.any():
                        keep &= (table[upper] <= hi[upper, None]).all(axis=0)
            require(np.array_equal(keep, support.mask[i, k]), "registered key mismatch")
            if not keep.any():
                continue
            limits, cap = all_templates(cx, cy) if keep.all() else extrema(cx, cy, f[keep])
            lo, hi, dl, dh = limits
            bounds.append(limits if sign > 0 else (-hi, -lo, -dh, -dl))
            caps[sign, k] = cap
    require(caps and caps == support.branches, "finite center caps")
    for seq, target, op in zip(zip(*bounds), (support.low, support.high, support.dl, support.dh),
                               (np.min, np.max, np.min, np.max), strict=True):
        require(np.array_equal(op(seq, axis=0).astype(np.int64)*U, target), "finite support")


def certificate(v, caps):
    """Independent minimum over surviving signed centers, including ambiguous signs."""
    ratios = []
    for (sign, k), cap in caps.items():
        disk, ring = disk_ring(CENTERS[k])
        num = sign * int(v[disk].sum())
        require(sign in (-1, 1) and not v[ring].any() and 0 <= num <= cap, "center bound")
        if cap:
            ratios.append(F(num, cap))
    require(ratios, "no nonzero branch")
    return min(ratios)


def replay_prediction(raw, codes, initial):
    """No truth or group metadata in the audit of the pre-seal guarantee."""
    maps, cert = output(raw)
    lo, hi, records = infer(codes, initial)
    require(raw == pack(initial, lo, hi, records), "sealed forward replay differs")
    z, a, b = map(ticks, (initial, lo, hi))
    verify_optimum(maps["direct1"], initial, lo, hi, name="direct1")
    independent_closure(z, a, b, records)
    finite_check(z, a, b, records["registered"].support)
    ratios = {}
    for m in SIGNED:
        r = records[m]
        ratios[m] = certificate(ticks(maps[m])-z, r.support.branches)
        require(ratios[m] == F(*cert[m]["fraction"]), "guarantee mismatch")
    require(ratios["trend"] <= ratios["soft"] <= ratios["registered"], "nested certificates")
    return maps, records, ratios


def membership(meta, sign, z, t, records):
    """Only after replay: true center, signed shape, support and prior constraints."""
    xy = tuple(meta["center_xy"])
    x, y = xy
    u, w = meta["satellite_xy"]
    k = CENTERS.index(xy)
    key = (int(meta["shape"] == "square"), meta["radius_m"], meta["cap_radius_m"],
           meta["main_weight_64"], u-x, w-y, meta["satellite_radius_m"])
    j = PARAMS.index(key)
    require(records["registered"].support.mask[SIGNS.index(sign), k, j], "lost true template")
    amp = sign*(t-z)
    local = amp[y-13:y+14, x-13:x+14]
    radius = np.maximum(abs(Y-y), abs(X-x))
    require(not amp[radius >= 13].any() and (amp >= 0).all()
            and np.array_equal(local[1:-1, 1:-1], fields()[j].astype(np.int64)*U), "true shape")
    for axis in (0, 1):
        delta = np.diff(local, axis=axis).swapaxes(0, axis)
        require((abs(delta) <= 14*U).all() and (delta[:13] >= -4*U).all()
                and (delta[13:] <= 4*U).all(), "trend violation")
    toll = np.clip(36-4*radius[y-13:y+14, x-13:x+14], 8, 24)*U
    for base in (local, local.T):
        for p in (-1, 1):
            for q in (-1, 1):
                require((abs(local-base[::p, ::q]) <= toll).all(), "soft symmetry violation")
    for m, r in records.items():
        s = r.support
        require(((s.low <= t-z) & (t-z <= s.high)).all()
                and ((s.dl <= difference(t-z)) & (difference(t-z) <= s.dh)).all(), "support coverage")
        if m in SIGNED:
            require((sign, k) in s.branches, "true branch lost")
    return disk_ring(xy)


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
    maps, records, ratios = checked
    g, level = record["group"], record["level"]
    sign = -1 if level.endswith("_pit") else 1
    z, t = ticks(maps["initial"]), ticks(record["truth_m"])
    require((abs(np.diff(t, axis=1)) <= T//4).all() and (ticks(maps["lower"]) <= t).all()
            and (t <= ticks(maps["upper"])).all(), "world coverage")
    disk, ring = membership(record["metadata"], sign, z, t, records)
    require(relief(z, disk, ring) == 0 and sign*relief(t, disk, ring) >= F(80, 64), "signal")
    rows = {}
    prev = abs(t-z)
    for m in ("initial", "direct1", "trend", "soft", "registered"):
        x = ticks(maps[m])
        row = metrics(k, g, level, m, x, z, t, disk, ring, ratios.get(m))
        require((abs(t-x) <= prev).all(), "nested pointwise dominance")
        prev = abs(t-x)
        r = records.get(m)
        row.update(signs=None if m not in SIGNED else len(r.signs),
                   centers=None if m not in SIGNED else len(r.centers_xy),
                   candidates=None if r is None else r.candidates)
        rows[m] = row
    return rows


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


def decisions(counts, dev):
    return dict(h1=None if dev else counts["soft"]["joint"] >= 48,
                h2=None if dev else counts["soft"]["certified"]-counts["trend"]["certified"] >= 8)


def aggregate(trials, groups, dev):
    n = 4 if dev else 64
    require([row["group"] for row in groups] == list(range(n))
            and len(trials) == n*8*len(NAMES)
            and {(r["group"], r["level"], r["method"]) for r in trials}
            == {(i, level, m) for i in range(n) for level in LEVELS for m in NAMES},
            "incomplete batch")
    counts = {m: {f: None if groups[0][m+"_"+f] is None else sum(g[m+"_"+f] for g in groups)
                  for f in FLAGS} for m in NAMES}
    comparisons = {}
    for flag in ("certified", "actual", "joint"):
        d = [r["soft_"+flag]-r["trend_"+flag] for r in groups]
        comparisons[flag] = dict(net=sum(d), wins=d.count(1), ties=d.count(0), losses=d.count(-1))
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
    return dict(id="E019", split="development" if dev else "evaluation", n=n, scenes=n*8,
                methods=list(NAMES), center_certificates=list(SIGNED), hard_gate=True,
                points_per_method=n*8*N, contrasts_per_method=n*8*198, symmetric_per_method=n*8*99,
                counts=counts, soft_minus_trend=comparisons, **decisions(counts, dev),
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
    trials, groups = [], []
    samples, examples = defaultdict(dict), defaultdict(dict)
    for i, key in enumerate(sorted(records), start=1):
        codes, z = load_data(work / "images" / (key+".npz"), hashes[key])
        raw = read(work / "output" / (key+".npz"), LIMIT)
        require(sha(raw) == seals[key], "changed sealed prediction")
        checked = replay_prediction(raw, codes, z)
        r = records[key]
        group, level = r["group"], r["level"]
        require(level not in samples[group] and group in range(obj["groups"]), "ambiguous key")
        rows = one(key, r, checked)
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
                   freeze_sha256=obj["freeze_sha256"], prediction_sha256=pin)
    return trials, groups, summary


def csv_bytes(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        require(row.keys() == rows[0].keys(), "CSV schema drift")
        writer.writerow(row)
    return stream.getvalue().encode("utf-8")


def save(dest, trials, groups, summary):
    files = {"trials.csv": csv_bytes(trials), "groups.csv": csv_bytes(groups),
             "summary.json": encode(summary)}
    manifest = encode(dict(schema="E019.scores.1", split=summary["split"],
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
    args = p.parse_args()
    path = RUNTIME / args.split
    trials, groups, summary = evaluate(path, args.pin, args.split == "dev")
    digest = save(path / "scores", trials, groups, summary)
    print("scores", digest, "summary", sha(encode(summary)))
    print("soft", summary["counts"]["soft"], "certified delta",
          summary["soft_minus_trend"]["certified"], "H1", summary["h1"], "H2", summary["h2"])
