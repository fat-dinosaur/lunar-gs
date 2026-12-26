"""Compact evidence from post.py only. No dependency on replay scoring products."""
from collections import Counter
from math import fsum
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rebuild import AUDIT, PINS, digest, need, setup


def stats(numbers):
    seq = list(numbers)
    return dict(n=len(seq), lo=min(seq), mean=fsum(seq)/len(seq), hi=max(seq))


def contrast(batch):
    a = [x["methods"]["calibrated"] for x in batch]
    b = [x["methods"]["control"] for x in batch]
    both = [(i, j) for i, j in zip(a, b) if i["good"] and j["good"]]
    return dict(n=len(batch), active_both=sum(i["act"] and j["act"] for i, j in zip(a, b)),
                active_cal_only=sum(i["act"] and not j["act"] for i, j in zip(a, b)),
                active_control_only=sum(j["act"] and not i["act"] for i, j in zip(a, b)),
                good_both=len(both), good_cal_only=sum(i["good"] for i in a)-len(both),
                good_control_only=sum(j["good"] for j in b)-len(both),
                cal_better_both=sum(all(u < v for u, v in zip(i["loss"], j["loss"])) for i, j in both),
                control_better_both=sum(all(u > v for u, v in zip(i["loss"], j["loss"])) for i, j in both))


def evidence(folder, save):
    import post as p
    raw = (folder/"independent.json").read_bytes()
    cases = p.parse(raw)
    need(tuple(c["idx"] for c in cases) == p.IDS, "anonymous ids")
    votes, verdict = p.ballots(cases)
    p.record(folder/"verdict.json", p.pretty(verdict), False)
    p.record(folder/"ballots.csv", p.table(votes), False)
    summary = dict(pins=PINS, audit=AUDIT, independent_sha256=digest(raw), tests=verdict,
                   cases=len(cases), checks=len(cases)*len(p.METHODS), choices=len(cases)*len(p.audit.UPDATED),
                   bands={}, contrast={}, max_map={}, max_lb={}, max_weight={}, active_corners=Counter())
    for method in p.audit.FIXED:
        summary["max_map"][method] = max(c["trace"]["fixed"][method] for c in cases)
    for method in p.audit.UPDATED:
        decisions = [c["trace"]["choices"][method] for c in cases]
        for n in ("map", "lb", "weight"):
            summary["max_"+n][method] = max(m[n+"_error"] for m in decisions)
        summary["active_corners"].update(d["corner"] for d in decisions)
    summary["min_active_gap"] = min(d["gap"] for c in cases for d in c["trace"]["choices"].values()
                                    if d["corner"] != "stop")
    records = []
    for r in p.REGIMES:
        batch = [c for c in cases if c["regime"] == r]
        need(all(c["region"] == c["trace"]["window"] for c in batch), "region")
        summary["bands"][r] = dict(width=stats(c["region"][1]-c["region"][0] for c in batch),
                                   full=sum(c["region"] == [0., 1.] for c in batch),
                                   missed=[c["idx"] for c in batch if not c["covered"]],
                                   max_input_error=max(c["error"] for c in batch))
        for key, sub in (("smooth", True), ("nonflat", False)):
            subset = [c for c in batch if (c["family"] == "smooth") == sub]
            summary["contrast"][r+"_"+key] = contrast(subset)
            for m in p.METHODS:
                rows = [c["methods"][m] for c in subset]
                updated = m in p.audit.UPDATED
                records.append(dict(regime=r, terrain=key, method=m, scenes=len(rows),
                                    active=sum(i["act"] for i in rows) if updated else "",
                                    good=sum(i["good"] for i in rows), worse=sum(i["worse"] for i in rows),
                                    gap=sum(i["gap"] for i in rows) if updated else "",
                                    mean_L0=stats(i["loss"][0] for i in rows)["mean"],
                                    mean_L1=stats(i["loss"][1] for i in rows)["mean"],
                                    mean_gain0=stats(i["gain"][0] for i in rows)["mean"],
                                    mean_gain1=stats(i["gain"][1] for i in rows)["mean"]))
    scenes = []
    for c in cases:
        flags = {}
        for k in ("act", "good", "worse", "gap"):
            flags[k] = "".join(str(int(c["methods"][m].get(k, False))) for m in p.METHODS)
        scenes.append(dict(id=c["idx"], group=c["group"], family=c["family"], regime=c["regime"],
                           lo=c["region"][0], hi=c["region"][1], covered=int(c["covered"]), **flags))
    for name, data in (("post_groups.csv", p.table(votes)), ("post_scenes.csv", p.table(scenes)),
                       ("post_methods.csv", p.table(records)), ("post_counts.json", p.pretty(summary))):
        p.record(HERE/name, data, save)
    print("independent", digest(raw), verdict)


if __name__ == "__main__":
    need(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] == "--save"), "post_evidence.py TAG [--save]")
    evidence(setup(sys.argv[1]), len(sys.argv) == 3)
