"""R405 compare independent results, previous measurements and sealed arithmetic."""
from pathlib import Path
import sys
import csv
import math
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from lock405 import inventory, HERE, PUB, read, lf, origin, ROLES, memory, require, np
from score405 import (alt, permit, prepare, open_reference, export, records, RELEASE, Q)

T = HERE/"tables"


def rows(stem, root=T):
    with (root/(stem+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    return None if x == "" else float(x)


def same(a, b):
    return a == b or (None not in (a, b) and math.isclose(a, b, rel_tol=0, abs_tol=1e-8))


def legacy(allrows):
    old = PUB/"R402/tables"
    count = 0
    for sheet in ("points", "edges"):
        for r in rows(sheet, old):
            k = r["method"]
            if "small" in k:
                continue
            if "." in k:
                k = "cpu."+k.replace(".main", "").replace("_loose", ".loose")
            here = allrows[r["kind"], k, r["group"]]
            require(all(here[f] == v for f, v in r.items() if f not in ("method", "kind")), "R402 reuse")
            count += 1
    return count


def confirm(alt_result, data, paired, verdict, gate):
    sec = gate == "secondary"
    r = alt_result[gate]
    trials = verdict[gate]["trials"]
    own = verdict[gate]["mix"]
    require(trials == r["trials"] and all(own[k] == r["mix"][k]
            for k in ("wins", "strong", "protected", "passes", "complete_O")), "trial verdict")
    for key, diff in own["guard"].items():
        other = r["mix"]["guard"][key]
        require(diff["passed"] == other["passed"]
                and all(same(v, other["delta"][t]) for t, v in diff["delta"].items()), "protections")
    aliases = {"near": "nearH", "far": "farH", "high": "contrast"}
    checks = moves = 0
    for m, groups in r["measure"].items():
        method = alt(m, sec)
        for group, item in groups.items():
            if group == "O_lost":
                require(item == int(data["points", method, "O"]["old_loss"]), "O lost")
                continue
            kind, g = ("x4", group[3:]) if group.startswith("x4_") else ("points", group)
            x = data[kind, method, aliases.get(g, g)]
            for a, b in (("n", "ref"), ("passed", "ok10"), ("missing", "lost"),
                         ("cap100", "cap100"), ("mae", "mae_mm")):
                require(same(item[a], num(x[b])), (gate, m, group, a))
            checks += 1
    for key, groups in r["changes"].items():
        a, b = key.split("/")
        if "." not in b:
            b = a.split(".")[0]+"."+b
        for g, rec in groups.items():
            x = paired[alt(a, sec), alt(b, sec), aliases.get(g, g)]
            use = {"from_missing": "new_good", "to_missing": "lost_good", "both": "common"}
            require(all(int(x[use.get(k, k)]) == v for k, v in rec.items()), ("flows", key, g))
            moves += 1
    require(checks == 44*12 and moves == 70*6, "independent coverage")
    return checks, moves


def public():
    permit()
    inventory()
    other = read(HERE/"independent/score.json")
    require(other["seal"] == lf(HERE/"seal.json") and other["release"] == lf(RELEASE)
            and other["pre"] == lf(HERE/"independent/pre.json")
            and other["reference"] == read(PUB/"R391/receipt.json")["sha256"], "counter lock")
    datasets, pair, n = {}, {}, 0
    for kind in ("points", "x4", "y1"):
        for row in rows(kind):
            key = kind, row["method"], row["group"]
            require(key not in datasets, "duplicate")
            datasets[key] = row
            f = lambda s: int(row[s])
            require(f("both")+f("lost") == f("ref") == f("ok10")+f("total_fail10")
                    and f("both") == f("ok10")+f("fail10") <= f("predicted")
                    and f("N") == f("ref")+f("no_ref") == f("predicted")+f("missing"), "mass")
        for row in rows(kind+"_pairs"):
            a, b, g = row["before"], row["after"], row["group"]
            if kind == "points":
                pair[a, b, g] = row
            x, y = datasets[kind, a, g], datasets[kind, b, g]
            f = lambda s: int(row[s])
            require(f("common")+f("add") == int(y["both"]) and f("common")+f("drop") == int(x["both"])
                    and f("gain")-f("lose") == f("net") == int(y["ok10"])-int(x["ok10"])
                    and f("flips") == f("gain")+f("lose") and
                    f("common_ok_a")+f("lost_good") == int(x["ok10"]) and
                    f("common_ok_b")+f("new_good") == int(y["ok10"]), "transition")
            if kind != "points":
                require(sum(f(f"sign{i}{j}") for i in range(3) for j in range(3)) == int(x["relief_gt10"])
                        and sum(f(f"sign1{j}") for j in range(3)) == int(x["flat_reverse"])
                        and sum(f(f"sign{i}1") for i in range(3)) == int(y["flat_reverse"]), "sign")
            n += 1
    hist = {}
    for row in rows("joint"):
        key = tuple(row[t] for t in ("kind", "comparison", "gate", "group"))
        hist.setdefault(key, {})[row["status"]] = int(row["n"])
    for (kind, label, gate, g), record in hist.items():
        for i, m in enumerate(dict(Q)[label]):
            method = m if m in ROLES or gate == "half" else m+".loose"
            r = datasets[kind, method, g]
            for code, col in zip("012", ("lost", "fail10", "ok10"), strict=True):
                require(sum(n for state, n in record.items() if state[i] == code) == int(r[col]), "joint")
    require(len(datasets) == 132*27 and len(hist) == 27*8 and n == 234*21, "table count")
    verdict = read(T/"decision.json")
    print("public", len(datasets), n, len(hist), "R402", legacy(datasets))
    for gate in ("main", "secondary"):
        print(gate, "independent counts and flows", confirm(other, datasets, pair, verdict, gate))


def repeat(root):
    z, raw, domains = prepare(root, {}, True)
    d = open_reference(root, domains[0]["O"])
    tables, decision = records(d, z, raw, domains)
    for name, part in tables.items():
        require(export(part) == (T/(name+".csv")).read_bytes(), name)
    require(decision == read(T/"decision.json"), "verdict")
    print("full replay passed", memory())


if __name__ == "__main__":
    public()
    if len(sys.argv) == 3 and sys.argv[1] == "--local":
        repeat(Path(sys.argv[2]))
    elif len(sys.argv) > 1:
        raise SystemExit("verify405.py [--local ROOT]")
