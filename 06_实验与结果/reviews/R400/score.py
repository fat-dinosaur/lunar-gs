"""Open the artificial key only after recomputing the sealed predictions."""
import argparse
import csv
from collections import Counter
from io import StringIO
from math import dist
from statistics import median

from trial import (HERE, MODES, canonical, digest, json, os, subprocess, sys, run, blind, verify)
from explain83 import Scene, Problem, boxes


def count(rows, arm):
    c = Counter(n=len(rows), missing=0, old=0, hit=0, retain=0, false_write=0, missed=0,
                wrong_insert=0, insert=0, keep=0, ambiguous=0, inconsistent=0,
                unknown=0, tie=0, generated_action_excluded=0, generated_action_unknown=0,
                actions_checked=0, candidates_unknown=0)
    errors = []
    for row, key in rows:
        target = key["truth"]
        c["missing" if target >= 0 else "old"] += 1
        if arm == "least":
            pred = row[arm]["index"]
            label = "tie" if pred is None else ("keep" if pred == -1 else "insert")
        else:
            a = row["arms"][arm]
            pred, label = a["index"], a["label"]
            c["generated_action_excluded"] += a["states"][target+1] == "excluded"
            c["generated_action_unknown"] += a["states"][target+1] == "unknown"
            c["actions_checked"] += len(a["states"])
            c["candidates_unknown"] += a["states"].count("unknown")
        c[label] += 1
        if target == -1:
            c["retain"] += pred == -1
            c["false_write"] += label == "insert"
        else:
            c["hit"] += pred == target
            c["missed"] += pred != target
            c["wrong_insert"] += label == "insert" and pred != target
            if label == "insert":
                opts = key["xyz"]
                errors.append(dist(opts[pred], opts[target]))
    if arm == "least":
        for k in ("generated_action_excluded", "generated_action_unknown",
                  "actions_checked", "candidates_unknown"):
            del c[k]
    return dict(c, comparable_insert_m=errors)


def summarize():
    sealed = json.loads((HERE/"sealed.json").read_bytes())
    result, archive, fields = run()
    if result != sealed:
        raise ArithmeticError("sealed prediction mismatch")
    inputs = blind()
    keys = json.loads(subprocess.check_output([sys.executable, "-B", str(HERE/"panel.py"), "--key"],
                                            env=dict(os.environ, PYTHONIOENCODING="utf-8")))
    arms = [*MODES, "one_hull", "least"]
    ledger = StringIO()
    writer = csv.writer(ledger, lineterminator="\n")
    writer.writerow(["id", "kind", "in_model", "truth"]+arms+
                    ["joint_all", "separate_all", "root_all", "rms", "max", "probe_descent"])
    scores = {}
    checks = {}
    compact = []
    all_rows = []
    for x, key, row, evid in zip(inputs, keys, sealed["rows"], archive, strict=True):
        tag = row["id"]
        assert tag == x["id"] == key["id"] and digest(evid) == row["evidence"]
        scene = Scene(x)
        i = key["truth"]
        box = next(boxes(x, i, "joint"))
        primal = dict(status="feasible", a=key["alpha"], x=key["colors"])
        fits = Problem(scene, i, box).witness(key["alpha"], key["colors"])
        if key["valid"]:
            if not fits:
                raise ArithmeticError("generated in-model action did not verify")
            verify(x, i, box, False, primal)
        key["xyz"] = [v["xyz"] for v in x["options"]]
        all_rows.append((row, key))
        def code(arm):
            if arm == "least":
                p = row["least"]["index"]
                return p if p is not None else "tie"
            a = row["arms"][arm]
            return a["label"] if a["index"] is None else a["index"]
        def actions(arm):
            return "".join(s[0].upper() for s in row["arms"][arm]["states"])
        rec = row.get("reload", {})
        writer.writerow([tag, key["kind"], int(key["valid"]), i]+[code(a) for a in arms]+
                        [actions("joint"), actions("separate"), actions("one_hull"),
                         rec.get("rms"), rec.get("max_error"), rec.get("train", {}).get("improved")])
        compact.append(dict(id=tag, report=evid["joint"]))
    for ok, title in ((True, "in_model"), (False, "stress")):
        group = [(r, k) for r, k in all_rows if k["valid"] == ok]
        scores[title] = {name: count(group, name) for name in arms}
        loaded = [r["reload"] for r, _ in group if "reload" in r]
        scores[title]["reload"] = dict(n=len(loaded), kernels=sum(p["count"] for p in loaded),
                                       observed_above_tol=sum(p["precision_flag"] for p in loaded),
                                       max_residual=max(p["max_error"] for p in loaded),
                                       median_rms=median(p["rms"] for p in loaded),
                                       descent=sum(p["train"]["improved"] for p in loaded))
    checks["joint_only_exclusion"] = []
    checks["root_to_excluded"] = []
    checks["root_to_feasible"] = []
    for row, key in all_rows:
        if not key["valid"]:
            continue
        a = row["arms"]
        for j, (x, y, z) in enumerate(zip(*(a[m]["states"] for m in
                                             ("joint", "separate", "one_hull")), strict=True)):
            if x == "excluded" and y == "feasible":
                checks["joint_only_exclusion"].append([row["id"], j-1])
            if z == "unknown" and x != z:
                checks["root_to_"+x].append([row["id"], j-1])
    checks["independently_checked_boxes"] = sum(v["solves"] for r, _ in all_rows for v in r["arms"].values())
    checks["separating_pieces"] = sum(v["pieces"] for r, _ in all_rows for v in r["arms"].values())
    checks["nodes"] = sum(v["nodes"] for r, _ in all_rows for v in r["arms"].values())
    checks["total_fields"] = len(fields)
    scores["audit"] = checks
    return {"actions.csv": ledger.getvalue().encode("utf-8"),
            "score.json": (json.dumps(scores, indent=2, allow_nan=False)+"\n").encode("utf-8"),
            "proofs.json": canonical(compact)+b"\n"}


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    for name, output in summarize().items():
        p = HERE/name
        if args.create:
            with p.open("xb") as f:
                f.write(output)
        if p.read_bytes().replace(b"\r\n", b"\n") != output:
            raise ArithmeticError(name)
        print(name, len(output), "verified")


if __name__ == "__main__":
    main()
