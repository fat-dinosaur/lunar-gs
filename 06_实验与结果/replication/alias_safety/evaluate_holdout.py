"""Independent evaluation, allowed only after committing predictions."""
from argparse import ArgumentParser
from collections import Counter
import json

import numpy as np

from archive import BASE
from confirmation import DESIGN, common, images, parameters
from evidence import MASK, certify, contains, flag, freeze
from freeze_run import check_threads, identity, load, match


POSITIVE = ("near", "random")
NEGATIVE = ("strict", "unrelated")
OUT = BASE/"results.json"


def check_subset(cert):
    # Only three survivor bits occur in decide. Exhaust the quotient lattice
    # and also prove by direct checks that flipping every other bit has no effect.
    bits = (flag(2), flag(3), flag(4))
    other = MASK ^ sum(bits)
    masks = [sum(bit for j, bit in enumerate(bits) if i & (1 << j)) for i in range(8)]
    seen = {}
    for m in masks:
        seen[m] = cert.decide(m)
        if seen[m] != cert.decide(m | other):
            raise ArithmeticError("unexpected mask dependency")
    checked = 0
    for m in masks:
        for n in masks:
            if (m & n) == m:
                if seen[m] is not None and seen[m] != seen[n]:
                    raise ArithmeticError("deletion resurrected a match")
                checked += 1
    return checked


def counts(items, ids):
    active = [i for i in ids if items[i] is not None]
    right = [i for i in active if items[i]["correct"]]
    positive = [i for i in active if "h" in items[i]]
    out = dict(n=len(ids), success=len(right), wrong=len(active)-len(right),
               rejected=len(ids)-len(active), severe=sum(items[i]["severe"] for i in positive))
    if positive:
        for key in ("h", "b"):
            errors = [items[i][key] for i in positive]
            out[key+"_mean"] = float(np.mean(errors))
            out[key+"_max"] = float(max(errors))
    return out


def paired(a, b, ids):
    common = [i for i in ids if a[i] and b[i]]
    ok1 = {i for i in ids if a[i] and a[i]["correct"]}
    ok2 = {i for i in ids if b[i] and b[i]["correct"]}
    return dict(common=len(common), both=len(ok1 & ok2), protected_only=len(ok1-ok2),
                other_only=len(ok2-ok1), neither=len(ids)-len(ok1 | ok2))


def assess(seal, rows):
    classes = {label: [i for i, d in enumerate(DESIGN) if d[0] == label]
               for label in POSITIVE+NEGATIVE}
    positive = sorted(classes["near"]+classes["random"])
    scores = {k: [] for k in rows[0]["decision"]["outputs"]}
    subset_checks, violations = 0, 0
    equivalence = []
    coverage = []
    for i, r in enumerate(rows):
        p = parameters(i)
        d = r["decision"]
        cert = certify(freeze(r))
        subset_checks += check_subset(cert)
        if p["label"] == "strict":
            _, a = images(i)
            _, b = images(i, alias=True)
            if identity(a) != r["image_sha256"]:
                raise RuntimeError("strict image changed")
            equivalence.append(max(float(np.max(np.abs(x-y))) for x, y in zip(a, b)))
        inside = contains(d["boxes"], (p["height"], p["bias"]))
        if p["label"] in POSITIVE:
            coverage.append(dict(index=i, covered=inside,
                                 accepted=d["outputs"]["protected"] is not None))
        for name, output in d["outputs"].items():
            if output is None:
                scores[name].append(None)
            elif p["label"] in NEGATIVE:
                scores[name].append(dict(correct=False))
            else:
                h, b = abs(output[0]-p["height"]), abs(output[1]-p["bias"])
                scores[name].append(dict(correct=h <= 8. and b <= 1.25,
                                         severe=h > 120. or b > 12., h=h, b=b))
                if name == "protected" and inside:
                    if h > d["radius"][0]+1.e-9 or b > d["radius"][1]+1.e-9:
                        violations += 1
    all_ids = list(range(len(rows)))
    report = dict(source_sha256=seal["prediction_sha256_lf"], samples=len(rows),
                  mask_checks=subset_checks, conditional_violations=violations,
                  max_pixel_difference=max(equivalence), strict_pairs=len(equivalence),
                  all_positive=len(positive), covered=sum(c["covered"] for c in coverage),
                  accepted_outside=[c["index"] for c in coverage
                                    if c["accepted"] and not c["covered"]],
                  missed_truth=[c["index"] for c in coverage if not c["covered"]])
    default = {label: {k: counts(s, ids) for k, s in scores.items()}
               for label, ids in classes.items()}
    combined = {k: counts(s, all_ids) for k, s in scores.items()}
    report.update(results=default, all=combined,
                  paired_positive={k: paired(scores["protected"], s, positive)
                                   for k, s in scores.items() if k != "protected"},
                  status={label: dict(Counter(rows[i]["decision"]["status"] for i in ids))
                          for label, ids in classes.items()},
                  false_indices={k: [i for i, r in enumerate(s) if r and not r["correct"]]
                                 for k, s in scores.items()})
    report["groups"] = []
    for group, entry in enumerate(seal["groups"]):
        ix = entry["indices"]
        shifts = entry["estimates"]
        line_errors = {m: abs(v["solution"]-common(group)) if v["solution"] is not None
                       else None for m, v in shifts.items()}
        report["groups"].append(dict(group=group, label=DESIGN[ix[0]][0],
                                     vote_errors=line_errors,
                                     wrong={k: counts(s, ix)["wrong"] for k, s in scores.items()}))
    report["factors"] = {}
    for field, key in ((1, "period"), (2, "ratio"), (3, "noise"), (4, "axis")):
        data = {}
        values = sorted({DESIGN[i][field] for i in classes["near"]})
        for value in values:
            ids = [i for i in classes["near"] if DESIGN[i][field] == value]
            data[str(value)] = {name: counts(s, ids) for name, s in scores.items()}
        report["factors"][key] = data
    protected, strong = combined["protected"], combined["adaptive_dense"]
    better = (protected["wrong"] <= strong["wrong"] and
              protected["success"] >= strong["success"] and
              (protected["wrong"] < strong["wrong"] or protected["success"] > strong["success"]))
    invariants = bool(subset_checks == 27*len(rows) and violations == 0 and
                      len(equivalence) == 24 and max(equivalence) <= 1.e-6)
    near = default["near"]["protected"]["success"]
    useful = (invariants and near >= 60 and default["random"]["protected"]["success"] >= 9
              and protected["wrong"] == 0 and near > default["near"]["two_left"]["success"])
    report.update(invariants=invariants, practical=useful, beats_strong=better)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    check_threads()
    seal, rows = load()
    if args.replay:
        for i, r in enumerate(rows):
            expected = {k: v for k, v in r.items() if k != "decision"}
            if json.loads(json.dumps(match(i))) != expected:
                raise ArithmeticError(f"input or peak mismatch for {i}")
            if (i+1) % 24 == 0:
                print(i+1, "pairs replayed", flush=True)
        print(len(rows), "peak records verified")
    report = assess(seal, rows)
    if args.verify:
        if json.loads(OUT.read_text(encoding="utf-8")) != report:
            raise RuntimeError("evaluation changed")
        print("evaluation verified")
    else:
        with OUT.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        for name in ("invariants", "practical", "beats_strong", "covered",
                     "accepted_outside", "max_pixel_difference"):
            print(name, report[name])
        for method in report["all"]:
            print(method, *[(z[method]["success"], z[method]["wrong"])
                            for z in report["results"].values()])


if __name__ == "__main__":
    main()
