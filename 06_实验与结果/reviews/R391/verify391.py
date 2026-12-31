"""Public arithmetic by default. --local ROOT additionally replays the two parsers offline."""
from pathlib import Path
import csv
import io
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit391 import HERE, np, read, sha, require, audit, digest
from compare391 import compare
from single391 import permission, cached
from judge391 import decision, make_tables

TABLE = HERE/"tables"
LOCK = {"points.csv": "c60d4f6e90e6a5f7a5180fcce478ad23251c033ba044436f6a9ed2f71642940e",
        "edges.csv": "e9a13af48482370929e8985894a493b6ef263d0905316c775a744251507464d1",
        "paired.csv": "8842338ef160496c2d0c7fd4d7b05800d50cd03f2573b28c35eed80026c3b304",
        "decision.json": "9839a355c4b64763fa7a556f2bb6126141aa791540920c6d75a946549918f586"}


def public():
    permission()
    require(sha(HERE/"compare391.py") == read(HERE/"release.json")["compare_sha256"], "comparator")
    for name, pin in LOCK.items():
        require(sha(TABLE/name) == pin, name)
    require(sha(HERE/"independent/numbers.json") ==
            "fac831b667c0ecdf463b5bbafc1443fc2943877cf4c39f7bbcfdb75f701214c0", "counter")
    compare(TABLE)
    ledgers = {}
    doc = read(TABLE/"decision.json")
    for name in ("points", "edges"):
        with (TABLE/(name+".csv")).open(encoding="utf8", newline="") as f:
            table = {}
            for row in csv.DictReader(f):
                g, m, l = (row[k] for k in ("gate", "method", "group"))
                keys = ("N", "ref", "no_ref", "predicted", "missing", "both", "lost", "ok10",
                        "fail10", "total_fail10")
                a = {k: int(row[k]) for k in keys}
                a["cap100"] = float(row["cap100"])
                require(a["N"] == a["ref"]+a["no_ref"] == a["predicted"]+a["missing"]
                        and a["ref"] == a["both"]+a["lost"] == a["ok10"]+a["total_fail10"]
                        and a["both"] == a["ok10"]+a["fail10"] and a["both"] <= a["predicted"]
                        and 0 <= a["cap100"] <= 100, "denominator")
                if name == "points":
                    for n in ("1", "2"):
                        require(int(row["ok_px"+n])+int(row["over_px"+n]) == a["both"], "pixel")
                    if a["both"]:
                        require(abs(float(row["d_mae"])-float(row["D_mae"])) < 1e-9, "offset")
                table.setdefault(g, {})[m, l] = a
        ledgers[name] = table
    for g in ("half", "native"):
        p, e = (ledgers[key][g] for key in ("points", "edges"))
        require(decision(p, e) == doc[g], "decision")
        for m, l in p:
            if l == "all":
                require(p[m, l]["N"] == 196608 and p[m, l]["ref"] == 195696
                        and p[m, l]["predicted"] == read(HERE/"seal.json")["predictions_mm"][g][m]["n"]
                        and e[m, l]["N"] == 195072 and e[m, l]["ref"] == 193530, "population")
    with (TABLE/"paired.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            g, kind, a, b, l = (row[k] for k in ("gate", "kind", "before", "after", "group"))
            table = ledgers[kind][g]
            old, new = table[a, l], table[b, l]
            n = lambda key: int(row[key])
            require(old["both"] == n("common")+n("drop") and new["both"] == n("common")+n("add")
                    and n("net") == n("gain")-n("lose") == new["ok10"]-old["ok10"]
                    and n("flips") == n("gain")+n("lose")
                    and n("common_ok_a")+n("lost_good") == old["ok10"]
                    and n("common_ok_b")+n("new_good") == new["ok10"], "paired populations")
    print("Public checks passed")


def replay(root):
    from independent import cross
    seal, zsets, layers, direct = audit(root)
    require(seal == read(HERE/"seal.json"), "seal")
    require({k: digest(v) for k, v in direct.items()} == read(HERE/"proof.json")["direct_native"],
            "raw disparity")
    d, info = cached(root/"R391")
    rows, outcome = make_tables(d, zsets, layers, direct)
    for table, records in rows.items():
        memory = io.StringIO(newline="")
        w = csv.DictWriter(memory, fieldnames=records[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
        require(memory.getvalue().encode() == (TABLE/(table+".csv")).read_bytes(), "replay "+table)
    require(outcome == read(TABLE/"decision.json"), "decision")
    del direct, layers, zsets
    cross.trial()
    prior, other = cross.predictions(root)
    with (root/"R391/disp0.pfm").open("rb", buffering=0) as f:
        cross.digest(f, info["sha256"])
        alt = cross.rect(f)
    require(np.array_equal(d, alt, equal_nan=True), "PFM parser disagreement")
    nums = read(HERE/"independent/numbers.json")
    for gate, table in other.items():
        require(cross.summary(prior, table, cross.depth(alt)) == nums[gate], "alternate "+gate)
    print("Offline replay passed, including both PFM readers")


if __name__ == "__main__":
    public()
    if len(sys.argv) == 3 and sys.argv[1] == "--local":
        replay(Path(sys.argv[2]))
    elif len(sys.argv) != 1:
        raise SystemExit("verify391.py [--local ROOT]")
