"""Post-score inspection of vote-induced errors. No alternative gate is fitted."""
import json

from affine import parameters
from score import classify, load
from search import METHODS, gate


def diagnose(seal, records):
    for group in seal["bundles"]:
        for method in METHODS:
            solution = group["estimates"][method]["solution"]
            if solution is None:
                continue
            for i in group["indices"]:
                truth = parameters(i)
                r = records[i]
                peaks = r["methods"][method]["peaks"]
                kept = [p for p in peaks if abs(p[1]-r["nominal"]-solution) <= 1.5]
                item = classify(kept, truth, 0.075)
                if not item["accepted"] or (item["success"] and group["label"] != "strict"):
                    continue
                yield dict(index=i, method=method, label=group["label"], before=gate(peaks),
                           remaining=len(kept), old_rank=peaks.index(kept[0])+1,
                           height_error_m=item["dh"], bias_error_lines=item["db"],
                           had_valid_peak=any(classify([p], truth, 0.)["raw"] for p in peaks))


def disagreements(records):
    for i, r in enumerate(records):
        truth = parameters(i)
        if truth["kind"] != "near":
            continue
        a, b = [classify(r["methods"][method]["peaks"], truth, 0.075)
                for method in ("Ijoint", "Bjoint")]
        if a["success"] != b["success"]:
            yield dict(index=i, left=a["status"], right=b["status"],
                       both_raw_correct=a["raw"] and b["raw"])


if __name__ == "__main__":
    seal, records = load()
    faults = list(diagnose(seal, records))
    pairs = list(disagreements(records))
    diagnosis = dict(vote_errors=len(faults), distinct_sites=len({f["index"] for f in faults}),
                     singleton_without_correct_peak=sum(
                         f["before"] != "ok" and f["remaining"] == 1 and not f["had_valid_peak"]
                         for f in faults), discordant=len(pairs),
                     jointly_correct_raw=sum(p["both_raw_correct"] for p in pairs),
                     details=faults, pairs=pairs)
    print(json.dumps(diagnosis, ensure_ascii=False, allow_nan=False, indent=2))
