"""Compare a sealed R108 tally against all four grading products of the same public replay."""
from collections import Counter, defaultdict
from csv import DictReader
from io import StringIO
from math import fsum, isfinite
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rebuild import PINS, checkpath, digest, need, setup


class Differences:
    def __init__(self):
        self.numeric = defaultdict(list)
        self.counts = Counter()
        self.bad = []

    def check(self, key, official, value, numeric=()):
        need(set(official) == set(value), f"{key} fields")
        for field, x in value.items():
            y = official[field]
            if field in numeric:
                y = float(y)
                need(isfinite(y) and isfinite(x), key+" "+field)
                self.numeric[key.split("/")[0]+"."+field].append((x-y, key))
            else:
                self.counts[key.split("/")[0]] += 1
                if isinstance(y, str):
                    x = str(x)
                if x != y or type(x) != type(y):
                    self.bad.append(dict(row=key, field=field, independent=x, replay=y))

    def results(self):
        def bounds(data):
            delta, case = max(data, key=lambda d: abs(d[0]))
            return dict(lo=min(data)[0], hi=max(data)[0], max_abs=abs(delta), n=len(data),
                        changed=sum(d != 0 for d, _ in data), where=case if delta else None)
        return dict(exact_fields=self.counts, mismatches=self.bad,
                    independent_minus_replay={k: bounds(v) for k, v in self.numeric.items()})


REAL = ("h", "d", "gain_h", "gain_d", "shape")


def expected(c, name, p):
    r = c["methods"][name]
    row = dict(case=c["idx"], group=c["group"], family=c["family"], regime=c["regime"],
               method=name, h=r["loss"][0], d=r["loss"][1], gain_h=r["gain"][0],
               gain_d=r["gain"][1], shape=r["coef"], useful=int(r["good"]), worse=int(r["worse"]),
               action="", gap="", lb_h="", lb_d="", lo=c["region"][0], hi=c["region"][1],
               miss=int(not c["covered"]))
    if name in p.audit.UPDATED:
        row.update(action=int(r["act"]), lb_h=r["lb"][0], lb_d=r["lb"][1])
        if name in p.PROTECTED or (c["regime"] == "nominal" and name in ("single", "paired")):
            row["gap"] = int(r["gap"])
    return row


def fold_cases(group, batch, p):
    flags = dict(group=group)
    for regime in p.REGIMES:
        same = [x for x in batch if x["regime"] == regime]
        flags[regime+"_miss"] = int(not all(x["covered"] for x in same))
        flags[regime+"_failure"] = int(any(
            x["methods"][m]["worse"] or x["methods"][m]["gap"] for x in same for m in p.PROTECTED))
    for m in p.METHODS:
        wins = [c for c in batch if c["methods"][m]["good"]]
        nonflat = [c for c in wins if c["family"] != "smooth"]
        subset = [c for c in nonflat if c["regime"] != "nominal"]
        flags[m+"_count"] = len(subset)
        flags[m+"_relief"] = int(len(subset) >= 2)
        flags[m+"_all"] = int(any(c["regime"] == "stress" for c in wins))
        flags[m+"_steep"] = int(any(c["regime"] == "stress" for c in nonflat))
    return flags


def pairs(votes, criterion):
    gained = [r["group"] for r in votes if r[criterion] == 1]
    lost = [r["group"] for r in votes if r[criterion] == -1]
    return dict(gained=gained, lost=lost, net=len(gained)-len(lost), ties=64-len(gained)-len(lost))


def check_summary(D, summary, p, votes, answers, groups, strata):
    root = dict(id="E025", split="evaluation", n=64, scenes=768, rows=10752,
                failures=answers["H1"]["fail"], upper=answers["H1"]["upper"],
                kernel=pairs(votes, "h3"), calibration=pairs(votes, "h4"),
                passed={key: rec["passed"] for key, rec in answers.items()},
                smooth_only=[r["group"] for r in votes if r["only_flat"]])
    for field, ending in (("stress", "_all"), ("relief", "_relief")):
        root[field] = {m: sum(r[m+ending] for r in groups) for m in p.METHODS}
    details = summary.pop("details")
    D.check("summary", summary, root, ("upper",))
    need(set(details) == set(p.REGIMES), "conditions")
    for r, block in details.items():
        for key in ("failure", "miss"):
            v = key+"_groups"
            D.check("details/"+r, {v: block.pop(v)}, {v: sum(g[r+"_"+key] for g in groups)})
        need(set(block) == set(p.FAMILIES) | {"all"}, "subgroups")
        for f, by_method in block.items():
            need(set(by_method) == set(p.METHODS), "methods")
            for m, stat in by_method.items():
                rows = strata[r, f, m]
                n = len(rows)
                vals = dict(n=n)
                for k in ("action", "worse", "useful", "gap"):
                    flags = [x[k] for x in rows if x[k] != ""]
                    need(len(flags) in (0, n), "missing records")
                    vals[k] = sum(flags) if flags else None
                for key in REAL:
                    vals[key] = fsum(x[key] for x in rows)/n
                D.check("details/"+"/".join((r, f, m)), stat, vals, REAL)


def compare(folder, save):
    import post as p
    import post_evidence
    post_evidence.evidence(folder, False)
    independent = (folder/"independent.json").read_bytes()
    data = p.parse(independent)
    voting, answers = p.ballots(data)
    D = Differences()
    scores = checkpath(folder/"scores")
    receipt = p.parse(checkpath(scores/"receipt.json").read_bytes())
    files = ("scenes.csv", "trials.csv", "weights.csv", "summary.json")
    pool = {n: checkpath(scores/n).read_bytes() for n in files}
    checksums = {n: digest(bits) for n, bits in pool.items()}
    need(receipt == dict(files=checksums, prediction=PINS["prediction"], id="E025"), "score receipt")

    def csv_rows(key):
        for row in DictReader(StringIO(pool[key].decode())):
            need(None not in row and None not in row.values(), "malformed CSV")
            yield row

    cases = {x["idx"]: x for x in data}
    strata = defaultdict(list)
    seen = set()
    for rec in csv_rows("scenes.csv"):
        idx, name = rec["case"], rec["method"]
        need((idx, name) not in seen, "duplicate score")
        seen.add((idx, name))
        own = expected(cases[idx], name, p)
        D.check("scene/"+idx+"/"+name, rec, own, REAL)
        for f in ("all", own["family"]):
            strata[own["regime"], f, name].append(own)
    need(seen == {(k, m) for k in p.IDS for m in p.METHODS}, "scores incomplete")
    seen.clear()
    for rec in csv_rows("weights.csv"):
        idx, name = rec["case"], rec["method"]
        need((idx, name) not in seen, "duplicate weight")
        seen.add((idx, name))
        weights = cases[idx]["methods"][name]["weights"]
        target = dict(case=idx, method=name, **{"w"+str(i): v for i, v in enumerate(weights)})
        D.check("weights/"+idx+"/"+name, rec, target)
    need(seen == {(k, m) for k in p.IDS for m in p.audit.UPDATED}, "weights incomplete")
    groups = [fold_cases(g, [c for c in data if c["group"] == g], p) for g in range(64)]
    for own, rec in zip(groups, csv_rows("trials.csv"), strict=True):
        D.check("group/"+str(own["group"]), rec, own)
    check_summary(D, p.parse(pool["summary.json"]), p, voting, answers, groups, strata)
    report = dict(independent_sha256=digest(independent), scores=checksums, **D.results())
    p.record(HERE/"post_comparison.json", p.pretty(report), save)
    print("discrete differences", len(D.bad))
    need(not D.bad, "preserved mismatches in post_comparison.json")


if __name__ == "__main__":
    need(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] == "--save"), "post_compare.py TAG [--save]")
    compare(setup(sys.argv[1]), len(sys.argv) == 3)
