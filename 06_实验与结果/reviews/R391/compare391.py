"""Join the two sealed evaluations on method/gate/layer, without raw data or re-fitting."""
import csv
from pathlib import Path
import sys
from math import isclose
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit391 import HERE, read, require, sha
from single391 import permission


def method(name):
    return name.replace("_initial", "0").replace("_final", "60")


def keyed(p, keys):
    with p.open(encoding="utf8", newline="") as f:
        rows = {}
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys)
            require(key not in rows, "duplicate")
            rows[key] = row
        return rows


def before(root):
    from hashlib import sha256
    from audit391 import audit, np
    seal, zsets, _, _ = audit(root)
    require(seal == read(HERE/"seal.json"), "seal")
    independent = read(HERE/"independent/precheck.json")
    agree = 0
    for gate, tag in (("half", "half"), ("native", "positive")):
        for key, rec in independent[tag].items():
            z = zsets[gate][method(key)]
            require(int(np.isfinite(z).sum()) == rec["coverage"] and
                    sha256(z.astype("<f8").tobytes()).hexdigest() == rec["sha256_f64le"],
                    "independent prediction: "+key)
            agree += 1
    require(agree == 30, "precheck count")
    print("Agreed pre-reference arrays", agree)


def compare(report):
    permission()
    other = HERE/"independent"
    t = read(other/"numbers.json")
    require(t["reference_sha256"] == read(HERE/"receipt.json")["sha256"]
            and t["precheck_sha256"] == sha(other/"precheck.json"), "changed input")
    points, edges = [keyed(report/(stem+".csv"), ["gate", "method", "group"])
                     for stem in ("points", "edges")]
    paired = keyed(report/"paired.csv", ["gate", "kind", "before", "after", "group"])
    entries = comparisons = 0
    cap_diff = 0.
    cols = {"size": "N", "ref": "ref", "covered": "predicted", "answered": "both",
            "missed": "lost", "pass10": "ok10", "wrong_sign": "flat_reverse"}
    for gate, ref_gate in (("half", "half"), ("native", "positive")):
        for name, kinds in t[ref_gate]["stats"].items():
            for kind, table in (("points", points), ("horizontal4", edges)):
                for layer, item in kinds[kind].items():
                    key = (gate, method(name), "mix" if layer == "mixed" else layer)
                    r = table[key]
                    for k, value in item.items():
                        if k == "cap100_mm":
                            local = float(r["cap100"]) if r["cap100"] else None
                            if value is None:
                                require(local is None, str(key))
                            else:
                                require(isclose(local, value, abs_tol=1e-9, rel_tol=0), str(key))
                                cap_diff = max(cap_diff, abs(local-value))
                        else:
                            require(int(r[cols[k]]) == value, str((kind, key, k)))
                    entries += 1
        for relation, pair in t[ref_gate]["pairs"].items():
            a, b = map(method, relation.split("->"))
            forward = (gate, "points", a, b, "H")
            reverse = (gate, "points", b, a, "H")
            gain, loss = pair["H_gain"], pair["H_loss"]
            if forward in paired:
                row = paired[forward]
            else:
                row = paired[reverse]
                gain, loss = loss, gain
            require((gain, loss) == (int(row["gain"]), int(row["lose"])), relation)
            comparisons += 1
    require((entries, comparisons) == (210, 26), "cross-check coverage")
    print("Agreed", entries, "groups,", comparisons, "paired changes. Max cap difference", cap_diff)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--before":
        before(Path(sys.argv[2]))
    elif len(sys.argv) == 2:
        compare(Path(sys.argv[1]))
    else:
        raise SystemExit("compare391.py REPORT | --before ROOT")
