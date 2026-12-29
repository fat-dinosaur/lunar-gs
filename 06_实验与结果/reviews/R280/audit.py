"""R280 offline, aggregated stereo support only. No point products are written."""
import argparse
import csv
from hashlib import sha256
import io
import os
from pathlib import Path
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"

import numpy as np

from photo import NAMES, LIGHTS, OK, HIGH, compare_lamps, prepare, sample, measure, summarize, triple
from source import (HERE, LABEL, GEO, TOTAL, PAIRS, ROI, STRIP, SHAPE, need,
                    locks, frame, images, predictions, csv_rows)


def partitions(tag):
    yield "all", np.ones(tag.shape, bool)
    for i, key in enumerate(LABEL, 1):
        yield key, tag == i


def census(out, key, scope, mask, ref, pred, im):
    # q may be absent even if there is a finite projected left scan.
    n = int(mask.sum())
    scan = np.isfinite(ref.z)
    for label, flag in partitions(ref.labels):
        use = flag & mask
        q = ref.q & use
        row = dict(pair=key, scope=scope, label=label, n=int(use.sum()),
                   left_valid=int((use & im.vl).sum()), outside_roi=int((use & ~ROI).sum()),
                   no_scan=int((use & ~scan).sum()), scan_not_q=int((use & scan & ~q).sum()),
                   q=int(q.sum()), no_pred=int((q & ~pred.live).sum()),
                   scored=int((q & pred.live).sum()))
        need(row["q"] == row["scored"]+row["no_pred"] and
             row["n"] == row["q"]+row["no_scan"]+row["scan_not_q"], "Q partition")
        out["census"].append(row)
    need(sum(r["n"] for r in out["census"][-4:]) == n, "terrain partition")


def full(out, key, ref, cam):
    y, x = np.nonzero(ref.q)
    rho, status = sample(cam, y, x, ref.d[y, x])
    for label, idx in partitions(ref.labels[y, x]):
        out["full_q"].append(dict(pair=key, label=label, n=int(idx.sum()),
                                  **summarize(rho[idx], status[idx])))


def one_group(out, meta, values, codes):
    n = values.shape[-1]
    base = dict(**meta, n=n)
    ok = (codes & 7) == OK
    same_set = ok[:, :3].all(axis=1)
    both = same_set.all(axis=0)
    out["repeat"].append(dict(**base, **compare_lamps(values, both)))
    if meta["layer"] in ("all", "core") and not meta["scope"].endswith("_no_q"):
        # Post-table sensitivity requested in DENOMINATORS.md. Same hypotheses.
        for threshold, use in (("nonflat", np.isfinite(values[:, :3]).all(axis=1)),
                               ("strict", ((codes[:, :3] & HIGH) != 0).all(axis=1))):
            both_alt = use.all(axis=0)
            for j, tag in enumerate(LIGHTS):
                for rule, mask in (("one", use[j]), ("both", both_alt)):
                    extra = triple(values[j][:3, mask], NAMES[:3])
                    out["sensitivity"].append(dict(**base, light=tag, match=rule,
                                                   threshold=threshold, **extra))
    for j, tag in enumerate(LIGHTS):
        m = dict(**base, light=tag)
        scores = values[j]
        for i, name in enumerate(NAMES):
            out["quality"].append(dict(**m, method=name, **summarize(scores[i], codes[j, i])))
        for rule, mask in [("one", same_set[j]), ("both", both)]:
            stats = triple(scores[:3, mask], NAMES[:3])
            out["matched"].append(dict(**m, match=rule, **stats))
        use = ok[j, (0, 3, 4)].all(axis=0)
        control = triple(scores[[0, 3, 4]][:, use], ("Q", "minus8", "plus8"), True)
        out["controls"].append(dict(**m, **control))


def groups(out, key, scope, labels, values, codes, geom=None, core=None):
    for label, flag in partitions(labels):
        layers = [("all", flag)]
        if geom is not None:
            layers.extend((name, flag & (geom == i)) for i, name in enumerate(GEO))
            if label == "lower":
                need(not (core & ~flag).any(), "strict core")
                layers.append(("core", core))
        for zone, idx in layers:
            meta = dict(pair=key, scope=scope, label=label, layer=zone)
            if idx.all():
                one_group(out, meta, values, codes)
            else:
                one_group(out, meta, values[:, :, idx], codes[:, :, idx])


def validate_sample(key, y, x, values, codes):
    keep = np.isin((y-96) % 192, (0, 17, 39, 63)) & (((x-400) % 47 == 0) | (x == 1903))
    truth = csv_rows(HERE/"check/sample.csv")
    expected = {(r["pair"], r["light"], r["method"]):r for r in truth}
    need(len(truth) == len(expected) == 36, "independent coverage")
    max_err = 0.
    for j, light in enumerate(LIGHTS):
        common = int(((codes[j][:3, keep] & 7) == OK).all(axis=0).sum())
        for m, name in enumerate(NAMES[:3]):
            target = expected[key, light, name]
            a = summarize(values[j, m, keep], codes[j, m, keep])
            a.update(n=int(keep.sum()), common=common, planned=792)
            for col in ("planned", "n", "missing", "zero", "low", "valid", "lt03", "common"):
                need(a[col] == int(target[col]), ("independent count", key, name, light, col))
            if a["valid"]:
                max_err = max(max_err, abs(a["median"]-float(target["median"])))
            else:
                need(target["median"] == "", "empty sample")
    need(max_err <= 1.e-8, "independent median")
    return max_err


def b_groups(out, key, pred, ref, im, cams):
    for scope, mask in pred.regions.items():
        census(out, key, scope, mask, ref, pred, im)
        need(pred.live[mask].all(), "prediction at every anchor")
        if scope == "block":
            need(ref.q[mask].all() and pred.main[mask].all(), "targets")
            subsets = [(scope, mask)]
        else:
            subsets = [(scope+"_q", mask & ref.q), (scope+"_no_q", mask & ~ref.q)]
        for name, sel in subsets:
            y, x = np.nonzero(sel)
            v, c = measure(cams, ref, pred, y, x)
            groups(out, key, name, ref.labels[y, x], v, c)


def station(out, site, paths, lock, buffer, offset, start):
    ref = frame(site, paths, lock)
    pairs = [site+"_30", site+"_270"]
    views = [images(key, paths, lock, ref) for key in pairs]
    cams = [prepare(v) for v in views]
    need(views[0].fb == views[1].fb, "same station")
    old = []
    for j, key in enumerate(pairs):
        im = views[j]
        pred = predictions(key, paths, lock, im, ref)
        old.append(pred.main)
        for scope, mask in (("frame", np.ones(SHAPE, bool)), ("roi", ROI), ("strips", STRIP)):
            census(out, key, scope, mask, ref, pred, im)
        full(out, key, ref, cams[j])
        order = [cams[j], cams[1-j]]
        y, x = np.nonzero(pred.main)
        values, codes = measure(order, ref, pred, y, x)
        err = validate_sample(key, y, x, values, codes)
        labels, geom, core = (a[y, x] for a in (ref.labels, ref.geom, ref.core))
        groups(out, key, "main", labels, values, codes, geom, core)
        idx = slice(offset, offset+len(y))
        for dest, src in zip(buffer, (labels, values, codes, geom, core), strict=True):
            dest[..., idx] = src
        offset += len(y)
        if key == "B_270":
            b_groups(out, key, pred, ref, im, order)
        print(key, "main", len(y), "sample max difference", err,
              "elapsed seconds", round(time.monotonic()-start, 1), flush=True)
        del pred, values, codes
    both = old[0] & old[1]
    need(all(int(lock.coverage[k]["common"]) == both.sum() for k in pairs), "lamp intersection")
    for label, sel in partitions(ref.labels):
        out["overlap"].append(dict(site=site, label=label, first=int((sel & old[0]).sum()),
                                   second=int((sel & old[1]).sum()), both=int((both & sel).sum())))
    return offset


def compute(paths):
    start = time.monotonic()
    lock = locks()
    out = {k:[] for k in ("census", "full_q", "overlap", "quality", "matched", "controls", "repeat", "sensitivity")}
    buffer = (np.empty(TOTAL, np.uint8), np.empty((2, 5, TOTAL), float), np.empty((2, 5, TOTAL), np.uint8),
              np.empty(TOTAL, np.uint8), np.empty(TOTAL, bool))
    offset = 0
    for site in "ABC":
        offset = station(out, site, paths, lock, buffer, offset, start)
    need(offset == TOTAL and sum(int(lock.coverage[k]["gross"]) for k in PAIRS) == 60121, "R258")
    need(sum(r["q"] for r in out["census"] if r["scope"] == "strips" and r["label"] == "all") == 1768892,
         "R258 Q")
    need(sum(r["both"] for r in out["overlap"] if r["label"] == "all") == 554767, "shared")
    groups(out, "pooled", "main", *buffer)
    return out


def save(out, write):
    for name, records in out.items():
        f = io.StringIO()
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k:format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
        path = HERE/(name+".csv")
        data = f.getvalue().encode()
        if write and not path.exists():
            with path.open("xb") as file:
                file.write(data)
        need(path.read_bytes() == data, name+" differs")
        print(name, len(records), sha256(data).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("polar", "photo", "init"):
        p.add_argument(name, type=lambda value:Path(os.path.abspath(value)))
    p.add_argument("--write", action="store_true", help="create missing aggregate tables only")
    args = p.parse_args()
    save(compute(args), args.write)
