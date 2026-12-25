"""Evaluate only after predictions and the vote file have been committed."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import subprocess

import numpy as np

from affine import DESIGN, images, parameters
from predict import BASE, checksum, proposals, sources
from search import METHODS, gate


LABELS = ("near", "random", "strict")
CUTS = (0., 0.05, 0.075, 0.10, 0.15)


def load():
    subprocess.run(["git", "ls-files", "--error-unmatch", "predictions.jsonl", "seal.json"],
                   cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "predictions.jsonl", "seal.json"],
                   cwd=BASE, check=True)
    seal = json.loads((BASE/"seal.json").read_text(encoding="utf-8"))
    pred = BASE/"predictions.jsonl"
    if sources() != seal["sha256_lf"] or checksum(pred) != seal["predictions_sha256_lf"]:
        raise RuntimeError("frozen sources or predictions have changed")
    records = [json.loads(line) for line in pred.read_text(encoding="utf-8").splitlines()]
    if (len(records) != len(DESIGN) or [r["index"] for r in records] != list(range(len(records)))
            or proposals(records) != seal["bundles"]):
        raise RuntimeError("inconsistent observation or group records")
    return seal, records


def check_equivalence(records):
    differences = []
    for i, row in enumerate(records):
        if DESIGN[i][0] != "strict":
            continue
        _, first = images(i)
        _, other = images(i, alias=True)
        identity = hashlib.sha256()
        for data in first:
            identity.update(data.astype("<f4", copy=False).tobytes())
        if identity.hexdigest() != row["image_sha256"]:
            raise RuntimeError("different strict observation")
        differences.append(max(float(np.max(np.abs(a-b))) for a, b in zip(first, other)))
    if max(differences) > 1.e-6:
        raise ArithmeticError("negative control is not equivalent")
    return dict(pairs=len(differences), max_pixel_difference=max(differences),
                bitwise_equal_count=sum(x == 0. for x in differences))


def classify(peaks, truth, threshold):
    status = gate(peaks, threshold)
    if not peaks:
        return dict(status=status, accepted=False, success=False, severe=False, raw=False)
    top = peaks[0]
    dh = abs(top[0]-truth["height"])
    db = abs(top[1]-truth["bias"])
    ok = dh <= 8. and db <= 1.25
    return dict(status=status, accepted=status == "ok", raw=ok, dh=dh, db=db,
                success=status == "ok" and ok, severe=status == "ok" and (dh > 120. or db > 12.))


def aggregate(items):
    accepted = [a for a in items if a["accepted"]]
    success = sum(a["success"] for a in items)
    result = dict(n=len(items), accepted=len(accepted), wrong=len(accepted)-success,
                  success=success, rejected=len(items)-len(accepted),
                  severe=sum(a["severe"] for a in items), raw=sum(a["raw"] for a in items),
                  status=dict(Counter(a["status"] for a in items)))
    if accepted:
        for key in ("dh", "db"):
            values = [v[key] for v in accepted]
            result[key+"_mean"] = float(np.mean(values))
            result[key+"_median"] = float(np.median(values))
    return result


def paired(a, b):
    common = [(left, right) for left, right in zip(a, b, strict=True)
              if left["accepted"] and right["accepted"]]
    both = sum(x["success"] and y["success"] for x, y in zip(a, b, strict=True))
    left = sum(x["success"] for x in a)-both
    right = sum(y["success"] for y in b)-both
    report = dict(common=len(common), both=both, left_only=left, right_only=right,
                  neither=len(a)-left-right-both)
    if common:
        report["common_mean_height_errors"] = [
            float(np.mean([p[j]["dh"] for p in common])) for j in (0, 1)]
    return report


def filtered(records, group_info, method):
    output = []
    errors = []
    accepted = 0
    for batch in group_info:
        estimate = batch["estimates"][method]
        shift = estimate["solution"]
        if shift is not None:
            accepted += 1
            errors.append(abs(shift-1.37))
        for i in batch["indices"]:
            peaks = records[i]["methods"][method]["peaks"]
            kept = [] if shift is None else [p for p in peaks
                                              if abs(p[1]-records[i]["nominal"]-shift) <= 1.5]
            output.append(classify(kept, parameters(i), 0.075))
    return dict(groups=len(group_info), accepted=accepted, within=sum(e <= 1.5 for e in errors),
                worst=max(errors, default=None), stations=aggregate(output))


def assess(seal, rows):
    report = dict(prediction_sha256_lf=seal["predictions_sha256_lf"],
                  equivalence=check_equivalence(rows))
    for label in LABELS:
        selected = [r for r in rows if DESIGN[r["index"]][0] == label]
        truth = [parameters(r["index"]) for r in selected]
        main = dict()
        group = [x for x in seal["bundles"] if x["label"] == label]
        summary = dict(default={}, cuts={}, votes={}, timing={})
        for method in METHODS:
            results = [r["methods"][method] for r in selected]
            for cut in CUTS:
                single = [classify(r["peaks"], t, cut) for r, t in zip(results, truth)]
                if cut == 0.075:
                    main[method] = single
                    summary["default"][method] = aggregate(single)
                summary["cuts"].setdefault(str(cut), {})[method] = aggregate(single)
            candidates = [(r["coarse"]["I"]+r["coarse"]["B"] if method.endswith("joint")
                           else r["coarse"][method]) for r in selected]
            covered = sum(any(abs(q[0]-t["height"]) <= 40. and abs(q[1]-t["bias"]) <= 4.
                              for q in peaks) for peaks, t in zip(candidates, truth))
            summary["default"][method]["seed_cover"] = covered
            summary["votes"][method] = filtered(rows, group, method)
            summary["timing"][method] = dict(
                mean_seconds=float(np.mean([r["seconds"] for r in results])),
                median_seconds=float(np.median([r["seconds"] for r in results])),
                mean_fine=float(np.mean([r["fine_n"] for r in results])),
                coarse=results[0]["coarse_n"])
        summary["paired"] = {left+"-"+right: paired(main[left], main[right])
                             for left, right in (("Ijoint", "Bjoint"), ("I", "B"),
                                                 ("B", "I4"), ("Bjoint", "I4"), ("I", "I4"))}
        if label == "near":
            factors = {}
            for j, name in enumerate(("period", "ratio", "noise", "slope", "angle_bin"), 1):
                groups = {}
                for k, row in enumerate(selected):
                    groups.setdefault(DESIGN[row["index"]][j], []).append(k)
                factors[name] = {str(v): {m: aggregate([main[m][k] for k in ix])
                                          for m in METHODS} for v, ix in groups.items()}
            summary["factors"] = factors
        report[label] = summary
    pos = report["near"]["default"]
    neg = report["strict"]["default"]
    report["supports_joint_gain"] = (pos["Bjoint"]["success"] > pos["Ijoint"]["success"]
                                     and pos["Bjoint"]["wrong"] <= pos["Ijoint"]["wrong"]
                                     and neg["Bjoint"]["accepted"] <= neg["Ijoint"]["accepted"])
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    seal, rows = load()
    report = assess(seal, rows)
    out = BASE/"results.json"
    if args.verify:
        if report != json.loads(out.read_text(encoding="utf-8")):
            raise ArithmeticError("summary changed")
        print("scores verified")
    else:
        with out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        print("near", report["near"]["default"])
        print("strict", report["strict"]["default"])
        print("gain", report["supports_joint_gain"])


if __name__ == "__main__":
    main()
