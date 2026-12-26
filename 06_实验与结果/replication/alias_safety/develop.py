"""Exploratory phase exclusively on alias_challenge's 180 disclosed cases."""
import json
from itertools import product

from archive import BASE, checksum
from rules import evaluate
from evidence import certify, contains, freeze

from affine import DESIGN, parameters
from score import load


def correct(i, p):
    truth = parameters(i)
    return (abs(p[0]-truth["height"]) <= 8. and abs(p[1]-truth["bias"]) <= 1.25)


def count(predictions):
    out = {}
    for label in ("near", "random", "strict"):
        ix = [i for i, d in enumerate(DESIGN) if d[0] == label]
        accepted = [i for i in ix if predictions[i] is not None]
        good = sum(correct(i, predictions[i]) for i in accepted) if label != "strict" else 0
        out[label] = [good, len(accepted)-good, len(ix)-len(accepted)]
    return out


def main():
    seal, rows = load()
    votes = {i: group["estimates"] for group in seal["bundles"] for i in group["indices"]}
    results = [evaluate(r, votes[i]) for i, r in enumerate(rows)]
    methods = {name: count([r["outputs"][name] for r in results])
               for name in results[0]["outputs"]}
    for name, stat in methods.items():
        print(name, *stat.values())
    grid = {}
    for a, rel in product((0.001, 0.002, 0.003, 0.005, 0.010), (0., 0.05, 0.10, 0.25)):
        pred = [certify(freeze(row), 2, a, rel).decide(results[i]["mask"])
                for i, row in enumerate(rows)]
        grid[f"{a:g}/{rel:g}"] = count(pred)
    misses = []
    for i, r in enumerate(results):
        truth = parameters(i)
        if truth["kind"] == "strict":
            continue
        if not contains(r["boxes"], (truth["height"], truth["bias"])):
            misses.append(dict(index=i, accepted=r["outputs"]["protected"] is not None))
    report = dict(input_sha256_lf=seal["predictions_sha256_lf"],
                  files={f: checksum(BASE/f) for f in ("archive.py", "evidence.py", "rules.py",
                                                         "develop.py")},
                  metrics="success,error,rejection", methods=methods,
                  absolute_relative=grid, truth_not_in_set=misses)
    path = BASE/"development.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != report:
            raise RuntimeError("development replay mismatch")
        print("replay OK")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    print("coverage failures", len(misses), sum(q["accepted"] for q in misses))
    for k, v in grid.items():
        print(k, v["near"], v["strict"])


if __name__ == "__main__":
    main()
