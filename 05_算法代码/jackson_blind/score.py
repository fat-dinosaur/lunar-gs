"""独立保管者在验收全部预测后才能使用的离线入口。

score.py test --package PRED --commitment DIGEST_FILE --truth LABEL_ROOT --out NEW_REPORT
仅接收 1..5/truth.npz。开发角色 dev 单独指向一份目录，不产生准入结论。
"""
from argparse import ArgumentParser
import csv
from io import StringIO
from pathlib import Path

import numpy as np

if __package__:
    from . import seals as s
    from .gate import decision, gate
    from .nominal import FULL, GSD, MID, N
else:
    import seals as s
    from gate import decision, gate
    from nominal import FULL, GSD, MID, N

FIELDS = {"lon_E", "lat_N", "height_m", "spacing_m", "row_bias_px"}


def label(path, meta, seen):
    raw = s.read_bytes(path, 1_000_000)
    data = s.unpack(raw, FIELDS, 1_000_000)
    z = data["height_m"]
    s.require(all(v.dtype == np.float64 for v in data.values()) and z.shape == (N, N)
              and np.isfinite(z).all() and s.scalar(data["spacing_m"]) == GSD
              and all(s.scalar(data[t]) == meta[t] for t in ("lon_E", "lat_N")),
              "wrong label grid or station")
    identity = s.identify(z)
    s.require(identity not in seen, "repeated reference grid")
    seen.add(identity)
    return z, s.scalar(data["row_bias_px"]), s.sha(raw)


def edges_for(tag, reference, prediction):
    rows, weights, errors = [], [], []
    for j, ref in enumerate(reference["edges"]):
        edge = prediction["edges"][j] if prediction else None
        delta = edge["delta_m"] if edge else None
        err = None if delta is None else delta-ref["delta_m"]
        if err is not None:
            weights.append(1./ref["weight_denominator"])
            errors.append(abs(err))
        rows.append(dict(**tag, key_a=ref["key_a"], key_b=ref["key_b"], bin15=ref["bin15"],
                         baseline_m=ref["baseline_m"], weight_denominator=ref["weight_denominator"],
                         reference_m=ref["delta_m"], prediction_m=delta, error_m=err))
    valid = len(errors) == len(rows) and all(r["full"] for r in prediction["endpoints"])
    return rows, dict(edges_full=len(errors), edges_total=len(rows),
                      edge_mae_weighted_m=float(np.average(errors, weights=weights)) if valid else None)


def diagnostics(key, domain, maps, nominal, reference):
    # Eight bins centred at NE, E, SE, S, SW, W, NW, N in clockwise order.
    y, x = np.indices((N, N))-MID
    bins = (np.floor((np.degrees(np.arctan2(x, -y))+22.5)/45.).astype(int)-1) % 8
    base = np.isfinite(maps["stereo"]) if maps else ~FULL
    before = s.before_orientation(maps, domain) if maps else ~FULL
    common = maps[domain] if maps else ~FULL
    sectors = []
    for i in range(8):
        at = bins == i
        sectors.append(dict(key=key, domain=domain, sector=i, total=int(at.sum()),
                            initial_missing=int((at & ~base).sum()),
                            orientation_lost=int((at & before & ~common).sum()),
                            missing=int((at & ~common).sum())))
    bearings = []
    for i in range(12):
        idx = [j for j, r in enumerate(reference["edges"]) if r["bin15"] == i]
        failed = sum(not nominal or not all(m["edges"][j]["full"] for m in nominal.values())
                     for j in idx)
        bearings.append(dict(key=key, domain=domain, bin15=i, edges=len(idx), unsupported=failed))
    return sectors, bearings


def evaluate(receipt, maps, layout, truth):
    z, bias, truth_digest = truth
    meta, result, nominal = receipt["binding"], receipt["result"], receipt["nominal"]
    key = meta["key"]
    reference = layout.apply(z, FULL)
    s.require(reference["ok"], "nominal layout outside reference")

    def support(domain):
        values = nominal.get(domain, {})
        return bool(values) and all(row["ok"] for row in values.values())

    six = int(maps["common6"].sum()) if maps else 0
    ten = int(maps["common"].sum()) if maps else 0
    first = gate(result, z[MID, MID], bias, six, support("common6"), ten, support("common"))
    first.update(key=key, window=layout.window, truth_sha256=truth_digest,
                 image_sha256=meta["image_sha256"], truth_m=z[MID, MID], row_bias_px=bias,
                 sparse_status=result["sparse"]["status"],
                 sparse_comparison=result["sparse"].get("comparison"))
    out = dict(cases=[first], methods=[], sectors=[], bearings=[], edges=[])
    for domain, methods in s.DOMAINS.items():
        mask = maps[domain] if maps else ~FULL
        stats = nominal.get(domain, {})
        if domain != "fixed":
            sectors, bearings = diagnostics(key, domain, maps, stats, reference)
            out["sectors"].extend(sectors)
            out["bearings"].extend(bearings)
        for name in methods:
            tag = dict(key=key, domain=domain, method=name)
            pred = stats.get(name)
            rows, edge_metrics = edges_for(tag, reference, pred)
            out["edges"].extend(rows)
            errors = maps[name][mask].astype(float)-z[mask] if maps else np.empty(0)
            e = np.abs(errors)
            center = float(maps[name][MID, MID]) if mask[MID, MID] else None
            oriented = 0
            if maps and name != "plane":
                oriented = int((np.isfinite(maps[name]) & ~maps[name+"_inside"]).sum())
            out["methods"].append(dict(**tag, **edge_metrics, count=e.size, coverage=e.size/(N*N),
                nominal_full=bool(pred and pred["ok"]), center_truth_m=z[MID, MID],
                center_prediction_m=center, center_error_m=None if center is None else center-z[MID,MID],
                center_disc_m=pred["center_disc_m"] if pred else None,
                orientation_excluded=oriented, mae_m=e.mean() if e.size else None,
                mean_m=errors.mean() if e.size else None,
                rms_m=np.sqrt(np.mean(errors**2)) if e.size else None,
                p95_m=np.percentile(e, 95.) if e.size else None, max_m=e.max() if e.size else None))
    return out


def score(split, package, commitment, truth, out):
    # Do not even resolve the withheld directory until all case files have been replayed.
    package, commitment = s.regular(package), s.regular(commitment)
    digest, checked = s.verify(package, split, commitment)
    truth, out = s.regular(truth), s.regular(out)
    s.separate(package, commitment, truth, out)
    s.require(not out.exists(), "report exists")
    paths = s.role_paths(truth, split, "truth.npz")
    seen = set()
    labels = [label(paths[r["binding"]["key"]], r["binding"], seen) for r, _, _ in checked]
    tables = {k: [] for k in ("cases", "methods", "sectors", "bearings", "edges")}
    for case, ref in zip(checked, labels, strict=True):
        records = evaluate(*case, ref)
        for name, rows in records.items():
            tables[name].extend(rows)
    summary = decision(split, tables["cases"])
    summary.update(schema=s.SCHEMA, prediction_sha256=digest, artifacts={})
    out.mkdir(parents=True)
    for name, rows in tables.items():
        text = StringIO(newline="")
        w = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        summary["artifacts"][name] = s.write_new(out/(name+".csv"), text.getvalue().encode("utf-8"))
    return s.write_new(out/"summary.json", s.encode(summary))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("split", choices=s.IDS)
    for arg in ("package", "commitment", "truth", "out"):
        ap.add_argument("--"+arg, type=Path, required=True)
    print(score(**vars(ap.parse_args())))
