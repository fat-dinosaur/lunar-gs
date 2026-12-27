"""Recompute E040 decisions from the released aggregates. No CDR or image libraries."""
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1]
ROOT = PUB.parent
OUT = PUB/"records/E040"
PID = "M188670665RC"
KS = range(-7, 8)
SHIFTS = {"E06":(.6, 0.), "E12":(1.2, 0.), "E16":(1.6, 0.), "E24":(2.4, 0.), "N16":(0., 1.6)}
MIN_N = 3573
PROTOCOL = PUB/"protocols/E040_东向亮差.md"
PREV = PUB/"records/E032/manifest.json"
PINS = {PROTOCOL:"7be840e0556d751114f3452b31e1a18636663657a8af222276961da89d5f9678",
        PREV:"e782f3b4dd2f30fa17da8f4bd6dc1e671aaa5599f0701e26cf7a550bfbc44b1f"}
REAL = {"east_ratio_min", "east_ratio_max", "px_min", "px_median", "px_max", "median", "p90"}


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def checked_inputs():
    for p, h in PINS.items():
        verify(digest(p) == h, p.name)
    manifest = json.loads(PREV.read_bytes())["inputs"]
    for k in KS:
        path = PUB/f"replication/E032/windows/k{k+7:02d}.json"
        verify(digest(path) == manifest[path.relative_to(ROOT).as_posix()], "approved rectangle")


def summarize(table):
    verify([(r["k"], r["shift"]) for r in table] == [(k, s) for k in KS for s in SHIFTS], "jobs")
    for r in table:
        losses = [r[f] for f in ("projection", "neighbor", "invalid", "nonpositive")]
        verify(r["planned"] == 3969 and r["edge_excluded"] == 127 and
               min(losses+[r["other_excluded"], r["n"]]) >= 0 and sum(losses)+r["pair_n"] == 3969 and
               r["n"]+r["other_excluded"] == r["pair_n"] and r["eligible"] == (r["n"] >= MIN_N),
               "denominators")
        verify(0 < r["east_ratio_min"] <= r["east_ratio_max"] and
               all(r[f] is None or isfinite(r[f]) for f in REAL), "finite")
        if r["n"] >= 128:
            verify(0 <= r["median"] <= r["p90"] and 0 <= r["shared"] <= r["n"] and
                   0 < r["px_min"] <= r["px_median"] <= r["px_max"], "summaries")
        else:
            verify(all(r[f] is None for f in ("median", "p90", "shared", "px_min", "px_median", "px_max")),
                   "small samples")
    for k in KS:
        verify(len({r["n"] for r in table if r["k"] == k}) == 1, "shared mask")
    results = {}
    for name in SHIFTS:
        rows = [r for r in table if r["shift"] == name and r["eligible"]]
        vals = [r["median"] for r in rows]
        results[name] = dict(valid=len(vals), le025=[r["k"] for r in rows if r["median"] <= .025],
                             le0174=[r["k"] for r in rows if r["median"] <= .0174],
                             median_of_medians=median(vals) if vals else None,
                             median_of_p90=median(r["p90"] for r in rows) if vals else None,
                             shared=sum(r["shared"] for r in rows), n=sum(r["n"] for r in rows),
                             px_min=min((r["px_min"] for r in rows), default=None),
                             px_max=max((r["px_max"] for r in rows), default=None))
    diag = dict(nondecreasing=[], dip=[], east_lower=[])
    for k in KS:
        vals = [r["median"] for r in table if r["k"] == k and r["eligible"]]
        if vals:
            a, b, c, d, n = vals
            if a <= b <= c <= d:
                diag["nondecreasing"].append(k)
            if c < min(b, d):
                diag["dip"].append(k)
            if c < n:
                diag["east_lower"].append(k)
    primary = results["E16"]
    hits = len(primary["le025"])
    missing = 15-primary["valid"]
    return dict(product=PID, h_m=0, development=True, n_windows=15, test="E16",
                hits=hits, missing=missing,
                verdict="met" if hits >= 5 else "unmet" if hits+missing < 5 else "insufficient",
                shifts=results, diagnostics=diag)


def display(s):
    print("E040 E16", s["hits"], "/ 15 at .025", s["verdict"], "at .0174",
          len(s["shifts"]["E16"]["le0174"]), "missing", s["missing"], flush=True)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()


def products(table):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    data = {OUT/"windows.csv":stream.getvalue().encode(), OUT/"summary.json":encode(summarize(table))}
    paths = [*PINS, HERE/"measure.py", HERE/"replay.py", HERE/"test_e040.py",
             PUB/"reviews/R189/readings.py", PUB/"reviews/R189/support.py",
             ROOT/"04_月球数据/repeat_projection/forward.py", ROOT/"04_月球数据/repeat_geometry/runtime.py"]
    data[OUT/"manifest.json"] = encode(dict(base="315184829", registration="d862a8b",
        inputs={p.relative_to(ROOT).as_posix():digest(p) for p in paths},
        outputs={p.name:sha256(b).hexdigest() for p, b in data.items()}))
    return data


if __name__ == "__main__":
    checked_inputs()
    with (OUT/"windows.csv").open(encoding="utf8", newline="") as f:
        rows = [{k:v if k == "shift" else None if not v else float(v) if k in REAL else int(v)
                 for k, v in r.items()} for r in csv.DictReader(f)]
    for p, b in products(rows).items():
        verify(p.read_bytes() == b, p.name)
    display(summarize(rows))
    print("Public replay PASS", digest(OUT/"manifest.json"))
