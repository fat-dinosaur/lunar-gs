"""Validate public tables. Optional --local replays the sealed CPU fields offline."""
from pathlib import Path
import sys
import csv
import math
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from score402 import (np, permission, HERE, B, RELEASE, read, lf, require, KEYS, prepare,
                      calculate, open_reference, export, decide)
from lock402 import SRC, versions, memory, GATES

TABLE = HERE/"tables"
ALT = HERE/"independent"


def read_csv(name):
    with (TABLE/(name+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def require_equal(a, b, key):
    if isinstance(a, float):
        require(b != "" and math.isclose(a, float(b), rel_tol=0, abs_tol=1.e-8), key)
    elif a is None:
        require(b == "", key)
    else:
        require(a == int(b), key)


def public():
    versions()
    permission()
    other = read(ALT/"score.json")
    require(other["locks"] == [lf(HERE/"seal.json"), lf(RELEASE)] and
            other["pre"] == lf(ALT/"pre.json") and other["receipt"] == lf(B/"receipt.json"), "other locks")
    records = read_csv("points")+read_csv("edges")
    idx = {(r["kind"], r["method"], r["group"]): r for r in records}
    require(len(idx) == len(records) == 37*25, "sheets")
    decisions = {}
    for key, r in idx.items():
        num = lambda k: int(r[k])
        require(num("ref")+num("no_ref") == num("N") == num("predicted")+num("missing")
                and num("both")+num("lost") == num("ref") == num("ok10")+num("total_fail10")
                and num("both") == num("ok10")+num("fail10") <= num("predicted"), "population")
        if key[0] == "points":
            for n in ("1", "2"):
                require(num("ok_px"+n)+num("over_px"+n) == num("both"), "pixels")
            require(num("old_missing") <= num("old_loss") <= num("old_ok"), "old")
        decisions[key] = dict(ok10=num("ok10"), cap100=float(r["cap100"]) if r["cap100"] else None,
                              old_loss=int(r.get("old_loss", 0)))
    require(decide(decisions) == read(TABLE/"decision.json"), "decision")
    pairs = read_csv("pairs")
    for r in pairs:
        a, b = (idx[r["kind"], r[k], r["group"]] for k in ("before", "after"))
        n = lambda k: int(r[k])
        require(n("gain")+n("lose") == n("flips")
                and n("gain")-n("lose") == n("net") == int(b["ok10"])-int(a["ok10"])
                and n("common")+n("drop") == int(a["both"]) and n("common")+n("add") == int(b["both"])
                and n("common_ok_a")+n("lost_good") == int(a["ok10"])
                and n("common_ok_b")+n("new_good") == int(b["ok10"]), "paired")
    aliases = dict(mixed="mix", near="nearH", far="farH", accepted="accept", changed="change")
    counts = dict(full="N", ref="ref", answers="both", miss="lost", ok="ok10",
                  mae_mm="mae_mm", signed_mm="bias_mm", cap100_mm="cap100",
                  near_gt100="below100", far_gt100="above100", reversed="flat_reverse")
    checks = 0
    for table, kind in (("points", "points"), ("dx4", "x4")):
        for arm, groups in other[table].items():
            name = arm.removesuffix(".direct")
            for key, row in groups.items():
                local = idx[kind, name, aliases.get(key, key)]
                for field, value in row.items():
                    require_equal(value, local[counts[field]], (kind, name, key, field))
                checks += 1
    for k, t in other["old_loss"].items():
        rec = idx["points", k.removesuffix(".direct"), "O"]
        require(other["old_ok"] == int(rec["old_ok"]) == 31995 and t["miss"] == int(rec["old_missing"])
                and t["miss"]+t["wrong"] == int(rec["old_loss"]), "old loss")
    codes = {}
    for r in read_csv("joint"):
        key = r["kind"], r["group"], r["gate"]
        codes.setdefault(key, {})[r["status"]] = int(r["n"])
    for (kind, group, gate), histogram in codes.items():
        require(sum(histogram.values()) == int(idx[kind, "classic", group]["ref"]), "joint denominator")
        names = KEYS if gate == GATES[0] else (*KEYS[:2], "classic.main_loose", "group.main_loose")
        for i, k in enumerate(names):
            row = idx[kind, k, group]
            for status, field in zip("012", ("lost", "fail10", "ok10"), strict=True):
                require(sum(n for state, n in histogram.items() if state[i] == status) == int(row[field]),
                        "joint marginal")
    for group, hist in other["joint"].items():
        require(codes["points", aliases.get(group, group), "half"] == hist, "independent transitions")
    require(checks == 37*13 and len(other["old_loss"]) == 37 and len(other["joint"]) == 8,
            "cross-check count")
    print("OK", len(records), "strata", len(pairs), "pairs", checks, "independent strata",
          len(other["old_loss"]), "old sets", len(other["joint"]), "histograms")


def replay(root):
    sys.path.insert(0, str(SRC))
    z, raw, groups = prepare(root, {}, replay=True)
    d = open_reference(root, groups[0]["O"])
    data, decision = calculate(d, z, raw, groups)
    for name, records in data.items():
        require(export(records) == (TABLE/(name+".csv")).read_bytes(), "replay "+name)
    require(decision == read(TABLE/"decision.json"), "replay verdict")
    print("CPU replay passed", memory())


if __name__ == "__main__":
    public()
    if len(sys.argv) == 3 and sys.argv[1] == "--local":
        replay(Path(sys.argv[2]))
    elif len(sys.argv) > 1:
        raise SystemExit("verify402.py [--local ROOT]")
