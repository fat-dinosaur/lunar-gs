"""Verify the entire E008 prediction commitment first. Score the fixed batch once."""
from argparse import ArgumentParser
import csv
from io import StringIO
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np

from nominal import FULL, GSD, MID, N
import seals as s

DEV_LABEL_SHA = "700b7ff700e568a3a6a9e677e4d85ede949e6a6903c0264867b92650b8dcf4fa"
LABEL_FIELDS = {"lon_E", "lat_N", "spacing_m", "row_bias_px", "height_m"}
EMPTY = np.zeros_like(FULL)
row, col = np.indices(FULL.shape)
SECTOR = (np.degrees(np.arctan2(col-MID, MID-row)) % 360. // 45.).astype(int)
SECTOR[MID, MID] = -1


def read_label(path, binding, seen):
    raw = s.read_bytes(path, 1_000_000)
    h = s.sha(raw)
    s.require((binding["split"] == "dev") == (h == DEV_LABEL_SHA), "wrong label role")
    z = s.unpack(raw, LABEL_FIELDS, 1_000_000)
    s.require(s.scalar(z["spacing_m"]) == GSD and s.scalar(z["lon_E"]) == binding["lon_E"]
              and s.scalar(z["lat_N"]) == binding["lat_N"], "grid or case mismatch")
    ref = z["height_m"]
    s.require(ref.shape == (N, N) and ref.dtype.kind == "f" and
              np.isfinite(ref).all(), "incomplete label field")
    line = s.scalar(z["row_bias_px"])
    identity = s.identify(ref)
    s.require(identity not in seen, "repeated reference terrain")
    seen.add(identity)
    return ref.astype(float), line, h


def gate(result, center, line, cells, support):
    q = result["chosen"]
    h = b = dz = db = None
    failed = []
    if result["status"] != "ok":
        failed.append("solver")
    if q is None:
        failed.append("no_peak")
    else:
        h, b = q["height_m"], q["bias_px"]
        dz, db = h-center, b-line
        if abs(dz) > 20.:
            failed.append("height")
        if abs(db) > 1.:
            failed.append("row")
    if 5*cells < 4*N*N:
        failed.append("coverage")
    if not support:
        failed.append("nominal")
    danger = q is not None and (abs(dz) > 40. or abs(db) > 4.)
    return dict(reference_center_m=center, reference_bias_px=line, chosen_m=h, chosen_bias_px=b,
                error_m=dz, row_error_px=db, n_common=cells, common_fraction=cells/(N*N),
                nominal_full=support, qualified=not failed, dangerous=danger,
                failed="|".join(failed))


def decision(split, rows):
    s.require(tuple(r["key"] for r in rows) == s.IDS[split], "wrong denominator")
    n_ok = sum(int(r["qualified"]) for r in rows)
    danger = sum(int(r["dangerous"]) for r in rows)
    return dict(split=split, n=len(rows), qualified=n_ok, dangerous=danger,
                proceed=(n_ok >= 4 and danger == 0) if split == "test" else None)


def errors(diff):
    if not diff.size:
        return dict(mae_m=None, signed_mean_m=None, rmse_m=None, p95_abs_m=None, max_abs_m=None)
    a = np.abs(diff)
    return dict(mae_m=np.mean(a), signed_mean_m=np.mean(diff), rmse_m=np.sqrt(np.mean(diff**2)),
                p95_abs_m=np.percentile(a, 95), max_abs_m=np.max(a))


def score_edges(tag, target, pred):
    rows = []
    for j, ref in enumerate(target["edges"]):
        value = None if pred is None else pred["edges"][j]["delta_m"]
        err = value-ref["delta_m"] if value is not None else None
        rows.append(dict(**tag, key_a=ref["key_a"], key_b=ref["key_b"], bin15=ref["bin15"],
                         inv_weight=ref["inv_weight"], baseline_m=ref["baseline_m"],
                         reference_delta_m=ref["delta_m"], estimate_delta_m=value,
                         signed_error_m=err, full=value is not None))
    n = sum(r["full"] for r in rows)
    n_spots = sum(p["full"] for p in pred["endpoints"]) if pred is not None else 0
    total = len(target["endpoints"])
    weighted = None
    if n == len(rows) and n_spots == total:
        weights = np.array([1./r["inv_weight"] for r in rows])
        weighted = float(np.average([abs(r["signed_error_m"]) for r in rows], weights=weights))
    return rows, dict(spots=total, spots_full=n_spots, edges=len(rows), edges_full=n,
                      edge_mae_weighted_m=weighted)


def surfaces(r, maps, layout, ref, target):
    rows, edges = [], []
    for domain in s.MASKS:
        mask = maps.get(domain, EMPTY)
        count = int(mask.sum())
        for method in s.METHODS:
            tag = dict(key=r["binding"]["key"], status=r["result"]["status"],
                       domain=domain, method=method)
            estimate = disc = orientation_failed = pred = None
            if maps:
                z = maps[method]
                pred = (r["nominal"][method] if domain == "common" else layout.apply(z, mask))
                if mask[MID, MID]:
                    estimate = float(z[MID, MID])
                disc = pred["center_disc_m"]
                if method != "plane":
                    orientation_failed = int((np.isfinite(z) & ~maps[method+"_inside"]).sum())
            diff = maps[method][mask]-ref[mask] if count else np.empty(0)
            reference = target["center_disc_m"]
            extra, pair = score_edges(tag, target, pred)
            rows.append(dict(**tag, **errors(diff), n=count, coverage=count/(N*N),
                             reference_center_m=ref[MID, MID], center_m=estimate,
                             center_error_m=estimate-ref[MID, MID] if estimate is not None else None,
                             reference_disc_m=reference, disc_m=disc,
                             disc_error_m=disc-reference if disc is not None else None,
                             nominal_full=bool(pred and pred["ok"]),
                             orientation_failed_finite=orientation_failed, **pair))
            edges.extend(extra)
    return rows, edges


def angles(key, maps, edges):
    common = maps.get("common", EMPTY)
    lost = s.before_orientation(maps) & ~common if maps else EMPTY
    sectors, bearings = [], []
    for b in range(-1, 8):
        use = SECTOR == b
        sectors.append(dict(key=key, bin45=b, cells=int(use.sum()),
                            missing=int((use & ~common).sum()),
                            orientation_lost=int((use & lost).sum()) if maps else None))
    # All six share the same finite common mask. Count physical edges once.
    primary = [r for r in edges if r["domain"] == "common" and r["method"] == "plane"]
    for b in range(12):
        group = [r for r in primary if r["bin15"] == b]
        bearings.append(dict(key=key, bin15=b, planned=len(group),
                             unsupported=sum(not r["full"] for r in group)))
    s.require(sum(r["planned"] for r in bearings) == len(primary), "angle out of range")
    return sectors, bearings


def evaluate(record, maps, layout, label):
    ref, line, truth_id = label
    target = layout.apply(ref, FULL)
    s.require(target["ok"], "reference geometry inconsistent with preflight")
    key = record["binding"]["key"]
    result = record["result"]
    rows, edges = surfaces(record, maps, layout, ref, target)
    qualified = all(row["nominal_full"] for row in rows if row["domain"] == "common")
    n = int(maps.get("common", EMPTY).sum())
    center = float(ref[MID, MID])
    sparse = result["sparse"]
    s_ok = sparse["status"] == "ok"
    loc = dict(key=key, truth_sha256=truth_id, image_sha256=record["binding"]["image_sha256"],
               status=result["status"], **gate(result, center, line, n, qualified),
               missing_init=int((~np.isfinite(maps["stereo"])).sum()) if maps else None,
               orientation_lost=int(s.before_orientation(maps).sum())-n if maps else None,
               sparse_status=sparse["status"], sparse_comparison=sparse["comparison"],
               sparse_support=sparse["support"],
               sparse_error_m=sparse["height_m"]-center if s_ok else None,
               sparse_row_error_px=sparse["bias_px"]-line if s_ok else None)
    for mode, x in result["modes"].items():
        for name in ("status", "n_heights", "n_evaluated", "first_m", "last_m", "gap"):
            loc[mode+"_"+name] = x.get(name)
    sectors, bearings = angles(key, maps, edges)
    return dict(locations=[loc], methods=rows, edges=edges, sectors=sectors, bearings=bearings)


def table(rows):
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def score(split, package, commitment, truth, out):
    root, pin_path = s.regular(package), s.regular(commitment)
    pin, verified = s.verify(root, split, pin_path)
    # Only now may the label directory be inspected, including path metadata.
    labels, report = s.regular(truth), s.regular(out)
    s.separate(root, pin_path, labels, report)
    s.require(not report.exists(), "report already exists")
    paths = s.role_paths(labels, split, "truth.npz")
    seen, tables = set(), {}
    for entry in verified:
        binding = entry[0]["binding"]
        label = read_label(paths[binding["key"]], binding, seen)
        for name, rows in evaluate(*entry, label).items():
            tables.setdefault(name, []).extend(rows)
    summary = decision(split, tables["locations"])
    report.mkdir(parents=True)
    identities = {k+".csv": s.write_new(report/(k+".csv"), table(v)) for k, v in tables.items()}
    summary.update(schema=s.SCHEMA, prediction_sha256=pin, tables_sha256=identities)
    s.write_new(report/"summary.json", s.encode(summary))
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("split", choices=s.IDS)
    for name in ("package", "commitment", "truth", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    print(s.encode(score(**vars(args))).decode("utf-8"), end="")
