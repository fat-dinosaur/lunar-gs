"""第二阶段，只从第一次提交和正式六份表格取数。"""
import argparse
import csv
import io
import math
from collections import defaultdict
from pathlib import Path

from chain import IDS, METHODS, VERSIONS, artifact, publish, require, sha, unpack

FIRST = "7b736811da3dc456accf946ae53d2e02a9511fda"
DIR = "06_实验与结果/reviews/R020/"
TOL = 1e-8


def table(data, keys):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8")))
    names = reader.fieldnames
    require(len(set(names)) == len(names), "duplicate columns")
    rows = {}
    for record in reader:
        index = tuple(record[k] for k in keys)
        require(index not in rows and None not in record and None not in record.values(), "invalid record")
        rows[index] = record
    return rows


def references(v):
    def frozen(name, *keys):
        return table(artifact(FIRST, DIR+name+".csv"), ("version", *keys))
    hashes = frozen("arrays", "case", "array")
    decisions = frozen("decisions", "case")
    errors = frozen("errors", "case", "domain", "method")
    kernels = frozen("footprints", "case", "method", "field")
    proof = unpack(artifact(FIRST, DIR+"evidence.json"))
    locations, methods = {}, {}
    for k in IDS:
        row = decisions[v, k]
        locations[k,] = dict(case=k, status=row["status"], bootstrap_error_m=float(row["chosen_err_m"]),
                             bias_error_px=float(row["chosen_err_px"]), sparse_status=row["sparse_status"],
                             sparse_error_m=float(row["sparse_err_m"]), sparse_error_px=float(row["sparse_err_px"]),
                             comparison=row["sparse_comparison"], dangerous=row["unsafe"], qualified=row["usable"])
        # 两域在这六份封存中逐格一致，第一阶段的共同域核可直接用于 fixed。
        require(hashes[v, k, "common"]["original_and_replay_sha256"] ==
                hashes[v, k, "fixed"]["original_and_replay_sha256"] and
                row["common"] == row["fixed"] and row["nominal40"] == row["guard40"] == "True",
                "unexpected support")
        for m in METHODS:
            q = kernels[v, k, m, "error"]
            shifted = math.fsum(abs(float(q[f"shift{i}_m"])) for i in range(1, 9))/8
            for domain in ("fixed", "common"):
                e = errors[v, k, domain, m]
                require(all(e[t] == errors[v, k, "common", m][t] for t in e if t != "domain"),
                        "different domains")
                methods[k, domain, m] = dict(
                    case=k, mask=domain, method=m, n=e["n"], coverage=float(e["fraction"]),
                    mae_m=float(e["mae_m"]), rmse_m=float(e["rmse_m"]), bias_m=float(e["bias_m"]),
                    q95_abs_m=float(e["p95_m"]), max_abs_m=float(e["max_m"]),
                    center_error_m=float(e["center_m"]), disc40_error_m=float(q["d40_m"]),
                    gaussian40_error_m=float(q["g40_m"]), nominal=q["nominal40"],
                    guard=q["guard40"], shifted_mae_m=shifted)
    r = proof[v]
    summary = dict(n=r["denominator"], locations_ok=r["usable"], dangerous=r["unsafe"],
                   split="test", prediction_sha256=proof["predictions"][v],
                   proceed=r["usable"] >= 2 and r["unsafe"] == 0)
    return {"locations.csv": locations, "methods.csv": methods, "summary.json": {(): summary}}


def run(root):
    groups = defaultdict(list)
    report = dict(first=FIRST, abs_tolerance=TOL, files={}, versions={})
    failures = []
    for v in VERSIONS:
        folder = root/"local/external/E007/test"/v
        totals = dict(exact_fields=0, numeric_fields=0, numeric_nonzero=0, failed=0, max_abs_delta=0.)
        for name, ref in references(v).items():
            data = (folder/name).read_bytes()
            report["files"][v+"/"+name] = sha(data)
            actual = ({(): unpack(data)} if name == "summary.json" else
                      table(data, ["case"] if name == "locations.csv" else ["case", "mask", "method"]))
            require(ref.keys() == actual.keys(), (name, "unmatched rows"))
            for key, row in ref.items():
                other = actual[key]
                require(row.keys() == other.keys(), (name, "unmatched columns"))
                for field, x in row.items():
                    y = other[field]
                    is_numeric = isinstance(x, float)
                    if is_numeric:
                        delta = abs(float(y)-x)
                        require(math.isfinite(delta), "nonfinite metric")
                        totals["numeric_fields"] += 1
                        totals["numeric_nonzero"] += int(delta != 0)
                        totals["max_abs_delta"] = max(totals["max_abs_delta"], delta)
                        bad = delta > TOL
                    else:
                        totals["exact_fields"] += 1
                        bad = type(x) is not type(y) or x != y
                        delta = int(bad)
                    if bad:
                        totals["failed"] += 1
                        failures.append(dict(version=v, file=name, key=key, field=field, independent=x, official=y))
                    groups[v, name, field, is_numeric].append((delta, "/".join(key), x, y, bad))
        report["versions"][v] = totals
    columns = []
    for (v, name, field, numeric), rows in sorted(groups.items()):
        d, k, a, b, _ = max(rows, key=lambda x: x[0])
        columns.append(dict(version=v, file=name, field=field, mode="abs" if numeric else "exact",
                            cells=len(rows), nonzero=sum(x[0] != 0 for x in rows), failed=sum(x[4] for x in rows),
                            max_abs_delta=d if numeric else "", example_key=k, independent=a, official=b))
    report["exceptions"] = failures
    return {"comparison.json": report, "columns.csv": columns}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    outputs = run(args.root)
    print(outputs["comparison.json"]["versions"])
    print(outputs["comparison.json"]["exceptions"][:5])
    publish(outputs, args.write)
    require(not outputs["comparison.json"]["exceptions"], "discrepancies")
