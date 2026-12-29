"""Use frozen map signatures and E042 evaluation packs for scoring only."""
import argparse
import csv
from pathlib import Path

import numpy as np

from shared import BASE, METHODS, RECORD, inputs, load, store, verify


def read(path):
    with np.load(path, allow_pickle=False) as bundle:
        return dict(bundle)


def check_maps(maps, cam):
    d = {k: m["disparity_px"] for k, m in maps.items()}
    fb = cam["K"][0, 0] * cam["baseline_m"]
    for k, value in d.items():
        ok = np.isfinite(value)
        if (not np.array_equal(fb/value, maps[k]["depth_m"], equal_nan=True)
                or np.isinf(value).any() or not ((value[ok] >= 64) & (value[ok] < 368)).all()):
            raise ValueError(k)
    for dst, a, b in ("PLR", "SRL", "HJF"):
        result = np.where(np.isfinite(d[a]), d[a], d[b])
        if not np.array_equal(result, d[dst], equal_nan=True):
            raise ValueError(dst)
    close = abs(d["L"] - d["R"]) <= 1
    if not np.array_equal(d["F"][close], (d["L"][close]+d["R"][close])/2):
        raise ValueError("F average")
    candidate = (d["F"] == d["P"]) | (d["F"] == d["S"])
    if (not np.array_equal(np.isfinite(d["F"]), np.isfinite(d["P"]))
            or not candidate[np.isfinite(d["P"]) & ~close].all()):
        raise ValueError("F support or selection")


def measures(mask, dz, bad_d, dd):
    n = int(mask.sum())
    empty = dict(med_px=None, bad_px=0, hit_px=0, bias_mm=None, mae_mm=None,
                 rmse_mm=None, med_mm=None, p95_mm=None, gross_n=0, gross_share=None)
    if n == 0:
        return empty
    delta = dz[mask]
    error = abs(delta)
    gross = error > 1000
    bad = int(bad_d[mask].sum())
    med, high = np.percentile(error, (50, 95))
    return dict(med_px=float(np.median(dd[mask])), bad_px=bad, hit_px=n-bad,
                bias_mm=float(delta.mean()), mae_mm=float(error.mean()),
                rmse_mm=float(np.sqrt((delta**2).mean())), med_mm=float(med),
                p95_mm=float(high), gross_n=int(gross.sum()),
                gross_share=float(error[gross].sum()/error.sum()) if error.sum() else None)


def paired(site, old, new, mask, errors, wrong):
    y, x = np.where(mask)
    previous, now = wrong[old][mask], wrong[new][mask]
    diff = abs(errors[new][mask])-abs(errors[old][mask])
    # 1504 by 1152 left ROI, 12 by 9 blocks with a narrower last column.
    index = ((y-32)//128)*12 + (x-400)//128
    count = np.bincount(index)
    total = np.bincount(index, weights=diff)
    valid = count > 0
    mean = np.divide(total, count, out=np.full(total.shape, -np.inf), where=valid)
    worst = int(mean.argmax()) if len(y) else None
    report = dict(site=site, old=old, new=new, n=len(y),
                  fixed=int((previous & ~now).sum()), broken=int((~previous & now).sum()),
                  both_wrong=int((previous & now).sum()), both_good=int((~previous & ~now).sum()),
                  better_z=int((diff < 0).sum()), equal_z=int((diff == 0).sum()),
                  worse_z=int((diff > 0).sum()), blocks=int(valid.sum()),
                  better_blocks=int((total < 0).sum()), worse_blocks=int((total > 0).sum()),
                  worst_u=400+128*(worst % 12) if len(y) else None,
                  worst_v=32+128*(worst // 12) if len(y) else None,
                  worst_n=int(count[worst]) if len(y) else None,
                  worst_delta_mm=float(mean[worst]) if len(y) else None)
    return report


def score_site(site, maps, ref):
    q = ref["q"]
    nq = int(q.sum())
    good = {k: q & np.isfinite(maps[k]["disparity_px"]) for k in METHODS}
    a, b, j = good["L"], good["R"], good["J"]
    union, inter = a | b, a & b
    if (not np.array_equal(union, good["F"]) or not np.array_equal(union | j, good["H"])):
        raise ValueError("Coverage mismatch")
    masks = [("own", k, good[k]) for k in METHODS]
    for name, keys, mask in [
            ("common", "LRFJ", inter & j), ("both", "LRFH", inter),
            ("union", "PSFH", union), ("original30", "H", a), ("original270", "H", b),
            ("only30", "LH", a & ~b), ("only270", "RH", b & ~a),
            ("added", "J", j & ~union), ("fallback", "F", union & ~j),
            ("joint_shared", "FJ", union & j)]:
        masks.extend((name, k, mask) for k in keys)
    errors, wrong, rows = {}, {}, []
    for key in METHODS:
        dz = (maps[key]["depth_m"] - ref["depth_m"])*1e3
        dd = abs(maps[key]["disparity_px"] - ref["disparity_px"])
        errors[key], wrong[key] = dz, dd > 2
        if not np.isfinite(dz[good[key]]).all() or not np.isfinite(dd[good[key]]).all():
            raise ValueError("Nonfinite evaluated error")
        for domain, k, mask in masks:
            if k != key:
                continue
            n = int(mask.sum())
            rows.append(dict(site=site, domain=domain, method=key, q=nq, n=n,
                             coverage=n/nq, **measures(mask, dz, wrong[key], dd)))
    pairs = [paired(site, old, new, union, errors, wrong)
             for old, new in ("PH", "SH", "FH", "PF", "SF")]
    counter = None
    if union.any():
        diff = abs(errors["H"])-abs(errors["F"])
        v, u = np.unravel_index(np.argmax(np.where(union, diff, -np.inf)), union.shape)
        counter = dict(u=int(u), v=int(v), increment_mm=float(diff[v, u]),
                       F_error_mm=float(errors["F"][v, u]), H_error_mm=float(errors["H"][v, u]),
                       J_available=bool(j[v, u]))
    return rows, pairs, counter


def save_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".15g") if isinstance(v, float) else v
                             for k, v in row.items()})


def score(run, pred, evaluation, out):
    lock = load(RECORD / "predictions.json")
    verify(BASE / "predictions.json", lock["base_sha256"])
    scans = load(BASE / "scores.json")
    paths = {}
    # Check every frozen file before opening any reference pack.
    for site in "ABC":
        cam, pl, _, pr = inputs(run, site)
        paths[site] = {"L": pl, "R": pr}
        for key, entry in lock["stations"][site]["predictions"].items():
            path = pred / f"{site}_{key}.npz"
            verify(path, entry["sha256"])
            paths[site][key] = path
        check_maps({k: read(p) for k, p in paths[site].items()}, read(cam))
    out.mkdir(parents=True)
    scores, transitions, counters = [], [], {}
    for site in "ABC":
        path = evaluation / f"{site}.npz"
        verify(path, scans[site]["reference_sha256"])
        maps = {k: read(p) for k, p in paths[site].items()}
        rows, pairs, counter = score_site(site, maps, read(path))
        scores.extend(rows)
        transitions.extend(pairs)
        counters[site] = counter
        print(site, len(rows), len(pairs), flush=True)
    save_csv(out / "scores.csv", scores)
    save_csv(out / "pairs.csv", transitions)
    store(out / "counterexamples.json", counters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "pred", "evaluation", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score(args.run, args.pred, args.evaluation, args.out)
