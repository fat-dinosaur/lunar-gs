"""Replay paired POLAR comparisons from committed aggregate statistics only."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import platform
import subprocess

from shared import BASE, METHODS, RECORD, ROOT, digest, load, store, verify

PROTOCOL = ROOT / "06_实验与结果/protocols"
CODE = Path(__file__).resolve().parent


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(a, b):
    require(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9), (a, b))


def read_rows(file):
    with (RECORD / file).open(encoding="utf8", newline="") as source:
        for row in csv.DictReader(source):
            yield {k: v if k in ("site", "domain", "method", "old", "new")
                   else None if not v else int(v) if v.isdigit() else float(v)
                   for k, v in row.items()}


def partition(total, *parts):
    for k in ("n", "bad_px", "hit_px", "gross_n"):
        require(total[k] == sum(x[k] for x in parts), k)
    for k, power in (("mae_mm", 1), ("rmse_mm", 2), ("bias_mm", 1)):
        close(total["n"] * (total[k] or 0)**power,
              sum(x["n"] * (x[k] or 0)**power for x in parts))


def domains(rows, original):
    by_key = {(r["domain"], r["method"]): r for r in rows}
    require(len(by_key) == len(rows) == 29, "Unexpected domain count")
    for r in rows:
        n, q = r["n"], r["q"]
        require(q == original["q"] and 0 <= n <= q, "Support")
        require(n == r["bad_px"] + r["hit_px"] and 0 <= r["gross_n"] <= n, "Count")
        close(n/q, r["coverage"])
    own = {k: by_key["own", k] for k in METHODS}
    union = {k: by_key["union", k] for k in "PSFH"}
    both = {k: by_key["both", k] for k in "LRFH"}
    l, r = by_key["only30", "L"], by_key["only270", "R"]
    lh, rh = by_key["only30", "H"], by_key["only270", "H"]
    added, fallback = by_key["added", "J"], by_key["fallback", "F"]
    for group in (union, both, {k: by_key["common", k] for k in "LRFJ"},
                  {k: by_key["joint_shared", k] for k in "FJ"}):
        require(len({x["n"] for x in group.values()}) == 1, "Pairing")
    require(l["n"] == lh["n"] and r["n"] == rh["n"], "Exclusive supports")
    for method, sun, extra in (("L", 30, l), ("R", 270, r)):
        name = f"{own[method]['site']}_{sun}"
        source = original["views"][name]
        for row, key in [(own[method], "sgbm"), (both[method], "both_lights")]:
            for stat in ("n", "bias_mm", "mae_mm", "rmse_mm"):
                close(row[stat], source[key][stat])
        partition(own[method], both[method], extra)
    for key in "PSF":
        partition(own[key], union[key])
    partition(union["P"], own["L"], r)
    partition(union["S"], own["R"], l)
    partition(union["F"], both["F"], l, r)
    partition(union["H"], both["H"], lh, rh)
    partition(by_key["original30", "H"], both["H"], lh)
    partition(by_key["original270", "H"], both["H"], rh)
    partition(union["H"], by_key["joint_shared", "J"], fallback)
    partition(union["F"], by_key["joint_shared", "F"], fallback)
    partition(own["H"], union["H"], added)
    partition(own["J"], by_key["joint_shared", "J"], added)
    return own, union, both


def compare(row, union):
    a, b = union[row["old"]], union[row["new"]]
    n = row["n"]
    require(n == a["n"] == b["n"], "Pair coverage")
    require(n == row["better_z"] + row["worse_z"] + row["equal_z"], "Depth transitions")
    require(a["bad_px"] == row["fixed"] + row["both_wrong"]
            and b["bad_px"] == row["broken"] + row["both_wrong"]
            and a["hit_px"] == row["broken"] + row["both_good"], "Disparity transitions")
    require(0 <= row["better_blocks"] + row["worse_blocks"] <= row["blocks"] <= 108,
            "Block counts")
    passed = (n > 0 and b["mae_mm"] < a["mae_mm"] and b["bad_px"] < a["bad_px"]
              and b["rmse_mm"] <= a["rmse_mm"])
    return dict(**row, old_mae_mm=a["mae_mm"], new_mae_mm=b["mae_mm"],
                old_rmse_mm=a["rmse_mm"], new_rmse_mm=b["rmse_mm"],
                net_fixes=row["fixed"]-row["broken"], passed=int(passed))


def build():
    contract = load(PROTOCOL / "E046.json")
    require(contract["roles"] == load(PROTOCOL / "E042.json")["roles"]
            and contract["split"] == "development" and contract["id"] == "E046"
            and contract["kind"] == "observation", "Source roster")
    edges = load(RECORD / "edges.json")
    sift = load(RECORD / "registration.json")
    predictions = load(RECORD / "predictions.json")
    for source in (sift, predictions):
        verify(BASE / "predictions.json", source["base_sha256"])
    scans = load(BASE / "scores.json")
    examples = load(RECORD / "counterexamples.json")
    stats, transitions = list(read_rows("scores.csv")), list(read_rows("pairs.csv"))
    require(len(stats) == 87 and len(transitions) == 15, "Table size")
    trials, stations = [], {}
    for site in "ABC":
        own, union, both = domains([r for r in stats if r["site"] == site], scans[site])
        trials_site = [compare(r, union) for r in transitions if r["site"] == site]
        flags = {r["old"] + r["new"]: r["passed"] for r in trials_site}
        require(set(flags) == {"PH", "SH", "FH", "PF", "SF"}, "Contrasts")
        trials.extend(trials_site)
        eyes = {}
        for side in ("left", "right"):
            g = sift["stations"][site][side]
            passed = g["n"] >= 20 and g["median_px"] <= 1 and g["tiles"] >= 4
            require(passed == g["passed"], "Geometry check")
            data = edges[f"{site}_{side}"]
            require(len(data) == 12, "Incomplete orientation evidence")
            eyes[side] = dict(sift_pass=passed,
                              near_peak=sum(max(abs(x), abs(y)) <= 1 for x, y, *_ in data),
                              center_wins=sum(z > d for _, _, _, z, d in data))
        if union["H"]["n"]:
            e = examples[site]
            close(e["increment_mm"], abs(e["H_error_mm"])-abs(e["F_error_mm"]))
        stations[site] = dict(eyes=eyes, q=scans[site]["q"], union=union["H"]["n"],
                              intersection=both["H"]["n"], comparisons=flags,
                              H_over_F_hits=own["H"]["hit_px"]-own["F"]["hit_px"],
                              H_extra=own["H"]["n"]-own["F"]["n"])
    summary = dict(id="E046", kind="observation", split="development",
                   source="NASA Ames POLAR Terrain 11", physical_terrains=1, stations=stations,
                   passes={k: sum(s["comparisons"][k] for s in stations.values())
                           for k in ("PH", "SH", "FH", "PF", "SF")})
    return trials, summary


def write_tables(out):
    rows, summary = build()
    out.mkdir(parents=True)
    with (out / "trials.csv").open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    store(out / "summary.json", summary)


def manifest(out):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    files = [*PROTOCOL.glob("E046*"), PROTOCOL / "E042.json", *CODE.glob("*.py"),
             BASE / "predictions.json", BASE / "scores.json",
             *(RECORD / name for name in ("registration.json", "edges.json", "predictions.json",
                                           "scores.csv", "pairs.csv", "counterexamples.json"))]
    inputs = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}
    require(not git("status", "--porcelain", "--", *inputs), "Commit inputs first")
    for path, sha in inputs.items():
        require(hashlib.sha256(git("show", "HEAD:"+path)).hexdigest() == sha, path)
    store(out / "manifest.json", dict(
        schema=1, id="E046", kind="observation", rows=len(build()[0]), inputs=inputs,
        dirty_inputs=False, revision=git("rev-parse", "HEAD").decode().strip(),
        outputs={n: digest(out / n) for n in ("summary.json", "trials.csv")},
        run=dict(split="development", source="POLAR Terrain 11", table_replay="public statistics"),
        environment=dict(python=platform.python_version(), os=platform.system())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", action="store_true")
    args = parser.parse_args()
    write_tables(args.out)
    if args.manifest:
        manifest(args.out)
