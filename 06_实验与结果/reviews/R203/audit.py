"""Offline R203 recheck. Default is read-only. --create writes new files only."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from itertools import product

from profiles import (HERE, K, W, baseline, candidates, check, compare, decision, inputs)
from timing import fold_example, overlap, physical


def compact(x):
    if isinstance(x, float):
        check(math.isfinite(x), "nonfinite summary")
        return float(format(x, ".12g"))
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [compact(v) for v in x]
    return x


def csv_text(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(compact(rows))
    return f.getvalue()


def sensitivity(folds, g):
    values = {}
    _, grid0 = candidates(g, "A2")
    for model in ("north", "A1", "shuffle"):
        _, grid = candidates(g, model)
        diff = grid != grid0
        out = dict(distinct_designs=int(diff.any(axis=1).sum()),
                   different_cells=int(diff.sum()))
        for w in W:
            def original(m):
                return [r for r in folds if (r["model"], r["width_m"], r["method"]) == (m, w, "I")]

            row, alt = original("A2"), original(model)
            check([r["k"] for r in alt] == [r["k"] for r in row] == list(K), "key order")
            out[str(w)] = dict(changed_k=[r["k"] for r, q in zip(row, alt)
                                         if r["tau"] != q["tau"]],
                               changed_endpoints=sum((r["a"], r["b"]) != (q["a"], q["b"])
                                                     for r, q in zip(row, alt)))
        values[model] = out
    return values


def evaluate():
    g, panels, support, records, fingerprint = inputs()
    ref, err = baseline(g, panels, support, records)
    direction = panels[128, 0]["direction"]
    check(all(panels[key]["direction"] == direction for key in product(W, K)), "direction")
    folds, groups = compare(g, ref)
    counter = fold_example()
    counter["same_as_64m_constant"] = (
        counter["selected"] == [v["tau"] for v in ref[64, "I"][2]])
    results = dict(source="183186ff8", inputs=fingerprint, matched_constant_rows=len(records),
                   max_constant_abs_error=err, decision=decision(groups),
                   novel_positions_or_times=0, geometry=physical(g, direction),
                   blank_lines=overlap(panels), fold_counterexample=counter,
                   compared_to_A2=sensitivity(folds, g))
    return {"summary.json": json.dumps(compact(results), ensure_ascii=False,
                                       indent=2, allow_nan=False)+"\n",
            "folds.csv": csv_text(folds), "groups.csv": csv_text(groups)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    generated = evaluate()
    if args.create:
        check(all(not (HERE / f).exists() for f in generated), "existing output")
    for name, data in generated.items():
        path = HERE / name
        if args.create:
            with path.open("x", encoding="utf-8", newline="") as f:
                f.write(data)
        check(path.read_text("utf-8") == data, f"mismatch: {name}")
    s = json.loads(generated["summary.json"])
    print(s["matched_constant_rows"], s["max_constant_abs_error"])
    print(json.dumps(s["decision"], ensure_ascii=False))
    print("PASS:", ", ".join(generated))


if __name__ == "__main__":
    main()
