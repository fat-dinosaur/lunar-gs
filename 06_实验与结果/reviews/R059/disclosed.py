"""R059 public release adapter. Pinned committed tables only, no controller paths."""
from collections import Counter
from fractions import Fraction as F
from itertools import pairwise
import csv
import io
import json
import math
import subprocess
import sys

from public_check import ROOT, HERE, R, locks, digest
from review import require, NAMES, ALGORITHMS, lift
from verify import strict_json, compare_disclosed

PROTOCOL = "c646e58b27fcffc73486253824e2aa34d2c6e8de"
FREEZE = "f39c0bf94562fe35c399322bac2ca87cd13c98bc"
INPUT = "e4e070748007fc63749c9a9660f4833d44cc144e"
PREDICT = "c7e30e10a033e6e8d3353da38a030acb4b94fb40"
REVEAL = "bc23e3860e6776aa1187b6bca6f526fae5856eac"
REVIEW = "35dd37c95166a3e44f55236b1ec20059d5ac5ab3"
DATA = "06_实验与结果/replication/E018/"
TABLE = "06_实验与结果/records/E018/"


def git(*args):
    return subprocess.check_output(["git", "--no-lazy-fetch", "--no-replace-objects", *args], cwd=ROOT)


def as_of(revision, name):
    return git("cat-file", "blob", revision+":"+name)


def assemble():
    locked = locks()
    chain = (PROTOCOL, FREEZE, INPUT, PREDICT, REVEAL)
    for earlier, later in pairwise(chain):
        git("merge-base", "--is-ancestor", earlier, later)
    git("merge-base", "--is-ancestor", FREEZE, REVIEW)
    stamps = {c: git("show", "-s", "--format=%cI", c).decode().strip() for c in (*chain, REVIEW)}
    for key in ("review.py", "public_check.py", "regen.py", "verify.py", "chord_review.py", "PLAN.md"):
        require(as_of(REVIEW, HERE.relative_to(ROOT).as_posix()+"/"+key) ==
                (HERE/key).read_bytes(), "changed reviewer code "+key)
    protocol = "06_实验与结果/protocols/E018_实施.md"
    require(digest(as_of(PROTOCOL, protocol)) == locked[protocol], "changed protocol")
    for f in ("freeze.json", "commitment.json"):
        require((R/f).read_bytes() == as_of(FREEZE, DATA+f) == as_of(REVEAL, DATA+f), "freeze drift")
    for stage, later_file in ((FREEZE, "input.json"), (INPUT, "prediction.json"), (PREDICT, "reveal.json")):
        require(not git("ls-tree", "-r", "--name-only", stage, "--", DATA+later_file, DATA+"raw_tables", TABLE),
                "unexpected early disclosure "+later_file)
    inputs = as_of(INPUT, DATA+"input.json")
    pred = as_of(PREDICT, DATA+"prediction.json")
    require(inputs == as_of(PREDICT, DATA+"input.json") == as_of(REVEAL, DATA+"input.json") and
            pred == as_of(REVEAL, DATA+"prediction.json"), "pin changes between stages")
    reveal = strict_json(as_of(REVEAL, DATA+"reveal.json"))
    receipt = as_of(REVEAL, TABLE+"receipt.json")
    inventory = as_of(REVEAL, DATA+"raw_tables/tables.json")
    for b, name in ((inputs, "input"), (pred, "prediction"), (receipt, "score"), (inventory, "table")):
        require(digest(b) == reveal[name+"_sha256"], "reveal mismatch "+name)
    seed = bytes.fromhex(reveal["artificial_seed_hex"])
    require(len(seed) == 32 and digest(seed) == strict_json(inputs)["seed_sha256"]
            == strict_json(as_of(FREEZE, DATA+"commitment.json"))["seed_sha256"], "seed commitment")
    idx = strict_json(inventory)["requests.csv"]
    require(len(idx["parts"]) == 5 and idx["rows"] == 9216, "inventory")
    req = bytearray()
    first = None
    for k, f in enumerate(idx["parts"], 1):
        name = f"requests_{k:02d}.csv"
        content = as_of(REVEAL, DATA+"raw_tables/"+name)
        require(f["name"] == name and digest(content) == f["sha256"] and content.endswith(b"\n")
                and content.count(b"\n") == f["rows"]+1, "raw shard "+name)
        header, _, body = content.partition(b"\n")
        if first is None:
            first = header
            req.extend(first+b"\n")
        require(header == first, "header variation")
        req.extend(body)
    require(digest(req) == idx["sha256"] and req.count(b"\n") == 9217, "table assembly")
    files = dict(requests=bytes(req), groups=as_of(REVEAL, TABLE+"groups.csv"),
                 summary=as_of(REVEAL, TABLE+"summary.json"), receipt=receipt,
                 seed=seed, inputs=inputs, predictions=pred)
    return files, dict(chain=chain, review=REVIEW, committed=stamps, freeze_files=len(locked),
                       rows_per_part=[s["rows"] for s in idx["parts"]],
                       manifest={k: digest(b) for k, b in files.items()})


def sign_precision(requests):
    counters = Counter()
    smallest = {}
    pmin = 1.
    states = {m: Counter() for m in ALGORITHMS}
    for row in csv.DictReader(io.StringIO(requests.decode("ascii")), strict=True):
        d = float(row["d"])
        di = lift(d)
        for m in ALGORITHMS:
            states[m][row[m+"_status"]] += 1
        primary = row["m"] == "8" and int(row["case"]) < 48 and int(row["case"]) % 2 == 1
        for name in NAMES:
            x = float(row[name])
            xi = lift(x)
            prod = x*d
            opposite = (xi < 0 < di or di < 0 < xi)
            worse = abs(xi-di) > abs(di)
            fp = prod < 0
            fpw = fp or abs(x) > 2*abs(d)
            for scope in (("all", "primary") if primary else ("all",)):
                counters[scope+"_cells"] += 1
                counters[scope+"_zeros"] += int(xi == 0)
                counters[scope+"_lost_product"] += int(xi != 0 and prod == 0)
                counters[scope+"_opposite_differences"] += int(opposite != fp)
                counters[scope+"_worse_differences"] += int(worse != fpw)
                counters[scope+"_subnormal_products"] += int(0 < abs(prod) < sys.float_info.min)
            if xi:
                pmin = min(pmin, abs(prod))
                if name not in smallest or smallest[name]["magnitude"] > abs(x):
                    smallest[name] = dict(key=row["key"], magnitude=abs(x), value=x, d=d)
    require(counters["all_cells"] == 34*9216 and counters["primary_cells"] == 34*1536, "diagnostic count")
    return dict(counts=dict(counters), minimum_nonzero_input_product_magnitude=pmin, smallest=smallest,
                min_raw_proposal=min(smallest[k]["magnitude"] for k in ALGORITHMS),
                min_among_all=min(v["magnitude"] for v in smallest.values()), all_status=states)


def diagnostics(rows, result):
    require(len(rows) == 64, "group count")
    values = result["guards"]["margins"]
    out = {}
    for field in values[0]:
        vals = [F(r[field]) for r in values]
        pos = min(range(len(vals)), key=lambda i: abs(vals[i]))
        out[field] = dict(satisfied=sum(x > 0 if field == "near_strict" else x >= 0 for x in vals),
                          exactly_zero=vals.count(0), closest_group=pos, closest_signed_margin=str(vals[pos]),
                          closest_signed_decimal=float(vals[pos]))
    return out


def inspect():
    files, bound = assemble()
    result = compare_disclosed(**files)
    source = strict_json(files["summary"])
    groups = list(csv.DictReader(io.StringIO(files["groups"].decode("ascii"))))
    signs = sign_precision(files["requests"])
    require(result["groups"]["differences"] == 0 and result["summary"]["differences"] == 0,
            "published differences "+str([result["groups"]["first"][:3], result["summary"]["first"][:3]]))
    require(all(not value for key, value in signs["counts"].items() if key.endswith("_differences")),
            "sign discrepancies")
    return dict(scope="E018 disclosed seed, table and prediction digests only", pins=bound, checks=result,
                exact_tests=diagnostics(groups, result), sign_crosscheck=signs,
                primary=source["strata"]["primary"], nested=source["nested"])


if __name__ == "__main__":
    obj = inspect()
    report = HERE/"disclosed.json"
    encoded = json.dumps(obj, sort_keys=True, allow_nan=False, indent=1)+"\n"
    if sys.argv[1:] == ["--record"]:
        with report.open("x", encoding="utf-8", newline="\n") as out:
            out.write(encoded)
    else:
        require(not sys.argv[1:] and report.read_text(encoding="utf-8") == encoded, "release replay changed")
    print(obj["checks"]["replayed"], obj["checks"]["votes"], obj["checks"]["passed"])
    print(obj["checks"]["summary"], obj["checks"]["groups"], obj["sign_crosscheck"]["counts"])
