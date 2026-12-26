"""Summarise the committed evidence without resampling or fitting."""
import csv
from fractions import Fraction as F
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
Q = F(1, 4)


def rows(name):
    with (ROOT/(name+".csv")).open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def check(ok):
    if not ok:
        raise ValueError("inconsistent R068 tables")


def main():
    scenes = rows("scenes")
    groups = rows("groups")
    bounds = {q["case"]: q for q in rows("bounds")}
    templates = {q["case"]: q for q in rows("templates")}
    check(len(bounds) == len(scenes) == 256 and len(groups) == 64)
    votes, tied, compared = {}, [], []
    for r in scenes:
        k = r["case"]
        b = bounds[k]
        check((r["group"], r["level"], r["box"]) == (b["group"], b["level"], b["box"]))
        old, fixed = F(b["box"]), F(b["fixed"])
        check(old < F(b["contact"]) <= fixed <= F(r["recovery"]))
        check(fixed == max(F(b["contact"]), F(r["shift_fixed"])))
        if F(r["shift_fixed"]) == old:
            tied.append(k)
        if b["alt"]:
            check(fixed <= F(b["alt"]) < F(r["recovery"]) and F(b["alt_shift_action"]) >= F(r["shift"]))
            compared.append(k)
        check((k in templates) == (old < Q))
        votes[k] = {name: int(F(r[name]) >= Q) for name in
                    ("actual", "box", "known_center", "holes", "no_contrast", "shift_fixed",
                     "shift", "shift_actual", "shift_joint")}
        votes[k].update(contact=int(F(b["contact"]) >= Q), fixed=int(fixed >= Q),
                        template=int(k not in templates or F(templates[k]["template_fixed"]) >= Q))
    check(sorted(tied) == sorted(json.loads((ROOT/"contacts.json").read_bytes())))
    calls = {}
    blocks = set()
    for r in groups:
        g = int(r["group"])
        batch = [t["case"] for t in scenes if int(t["group"]) == g]
        check(len(batch) == 4)
        calls[g] = {n: min(votes[k][n] for k in batch) for n in votes[batch[0]]}
        check(all(str(value) == r[key] for key, value in calls[g].items() if key in r))
        if calls[g]["actual"] and not calls[g]["box"]:
            blocks.update(k for k in batch if not votes[k]["box"])
    check(blocks == set(compared))
    crossed = [k for k in compared if F(bounds[k]["alt"]) < Q]
    excluded = {int(bounds[k]["group"]) for k in crossed}
    gap = {int(bounds[k]["group"]) for k in blocks}
    proved = {g for g in gap if calls[g]["fixed"]}
    print("condition,scenes,groups")
    for name in calls[0]:
        print(name, sum(v[name] for v in votes.values()), sum(v[name] for v in calls.values()), sep=",")
    print("Gap", sorted(gap), len(blocks))
    print("Fixed disjoint classes", sorted(proved), sorted(excluded), sorted(gap-proved-excluded))
    print("Fixed below quarter", crossed)
    print("Tighter with shift and same action", len(scenes)-len(tied))
    print("Failed even after moving again", [g for g in calls if not calls[g]["shift_joint"]])


if __name__ == "__main__":
    main()
