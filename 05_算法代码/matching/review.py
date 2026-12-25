"""Check the development design and regenerate method summaries and digests."""
import argparse
import csv
import hashlib
import json
import time
import tracemalloc

import numpy as np

from development import CANDIDATES, CONFIG, HERE, VIEWS, csv_text, matching, save


def load(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_assessment(rows):
    def key(row):
        return int(row["seed"]), row["view"], row["kind"], int(row["diameter_m"])

    expected = {(seed, view, kind, diameter) for seed in (3, 9) for view in VIEWS
                for kind in "PMF" for diameter in (4, 8, 16)}
    cases = {key(r): r for r in rows}
    if len(rows) != len(expected) or cases.keys() != expected:
        raise ValueError("case omitted, duplicated or outside development")
    if any(r["status"] != "ok" or r["method"] != "frozen" or
           int(r["n_common"]) != int(r["n_target"]) for r in rows):
        raise ValueError("frozen record includes a support or method change")
    screen = load("selection.csv")
    if len(screen) != 54 or {(r["method"], key(r)) for r in screen} != {
            (n, k) for n in CANDIDATES for k in expected if k[:2] == (3, "wide")}:
        raise ValueError("candidate screening changed")
    for row in screen:
        name = row.pop("method")
        if name == "A" and dict(method="frozen", **row) != cases[key(row)]:
            raise ValueError("the deployed winner differs from selection")


def summary(rows):
    result = []
    for seed in ("3", "9"):
        for view in VIEWS:
            subset = [r for r in rows if r["seed"] == seed and r["view"] == view]

            def avg(field, kind="PMF"):
                return np.mean([float(r[field]) for r in subset if r["kind"] in kind])

            row = dict(seed=seed, view=view)
            for method in ("base", "new"):
                for kind in "PMF":
                    row[method+"_"+kind+"_depth_ae_m"] = avg(method+"_depth_ae_m", kind)
                for metric in ("mae_m", "rmse_m", "bias_m", "saturated"):
                    field = method+"_"+metric
                    row[field] = avg(field)
            for field in ("confidence", "low_quartile_mae_m", "high_quartile_mae_m"):
                row[field] = avg(field)
            result.append(row)
    return result


def benchmark():
    from diagnostics import synthetic, WIDE, FOUR

    for angles in [WIDE, FOUR, [-16, -12, -8, -4, 4, 8, 12, 16]]:
        frames, _ = synthetic(angles, 0.375, sd=0.4)
        data = np.pad(frames, ((0, 0), (12, 12), (0, 0)), mode="reflect")
        matching.estimate(data, angles, 0.5)
        dt = []
        for _ in range(5):
            start = time.perf_counter()
            matching.estimate(data, angles, 0.5)
            dt.append(time.perf_counter()-start)
        tracemalloc.start()
        matching.estimate(data, angles, 0.5)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(len(angles), "views", np.median(dt)*1000, "ms", peak/2**20, "MiB traced")


def digest(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def main(verify):
    rows = load("assessment.csv")
    check_assessment(rows)
    grouped = summary(rows)
    save("summary.csv", csv_text(grouped), verify)
    check = next(r for r in grouped if r["seed"] == "9" and r["view"] == "wide")
    outcome = {k: bool(check["new_"+k] < check["base_"+k])
               for k in ("P_depth_ae_m", "mae_m")}
    files = [CONFIG, HERE.parent / "tests/test_matching.py"]
    files += [HERE.parent / "src/lunargs" / f for f in ("scene.py", "sweep.py", "matching.py")]
    files += [HERE / f for f in (
        "PLAN.md", "development.py", "diagnostics.py", "review.py",
        "selection.csv", "selection.json", "assessment.csv", "summary.csv",
        "response.json", "analytic.csv")]
    evidence = dict(
        protocol="E001 development only", candidate_freeze="0af42d6",
        selected_freeze="36fe0ce", selected="A", internal_check=outcome,
        rows=len(rows), comparisons_won={
            k: sum(float(r["new_"+k]) < float(r["base_"+k]) for r in rows)
            for k in ("mae_m", "rmse_m", "depth_ae_m")},
        sha256_lf={p.relative_to(HERE.parents[1]).as_posix(): digest(p) for p in files})
    text = json.dumps(evidence, indent=2, ensure_ascii=False) + "\n"
    save("manifest.json", text, verify)
    print(outcome, evidence["comparisons_won"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        benchmark()
    else:
        main(args.verify)
