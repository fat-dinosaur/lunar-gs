"""Restore sealed tables and rerun their arithmetic, without prediction or private storage."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from lunargs.records import EX, RECORDS, close_tree, digest, read_json
from tabular import check, put, restore

R = EX/"replication"
F9 = R/"E009_signatures"
F10 = R/"E010"
INPUT9 = "dd14cbf0d4bdd0d0e06c012b81082af7557fca5c4ad5a9f3896eaf80f60dc692"
PRED9 = "0121b72f710f2947cd9a3facd9243b0ddfd3ddacbe5bf61857e589bc67bb17d0"
SUM9 = "a333054651709342097e67a7b8feb9c54f0f51e4e75fcd640bb908d608720a0f"
INPUT10 = "515cb971110bc2c31059711d327ba7fd3700c4857ed26bb0cae92459ea41e597"
PRED10 = "a0b94d410d712b24739f6d1b99c7befa60b312dfb12e81bd8eea75c2f44a2743"
RAW10 = "a256a5dc2160682aea8528e5c1184a7d0636b71966e766e78ff5abe69a050246"
SUM10 = "38a7377e79a708a371babbce9336925ede313788971991856c7fd84b2a94eb3b"


def roles(cfg, dev, keys):
    def labels(a):
        return ["texture-"+str(k) for k in a]
    check(cfg["roles"] == {"development":labels(dev),"evaluation":labels(keys)}, "changed draw")


def restore9(cfg):
    check(digest(F9/"input.json")==INPUT9 and digest(F9/"seal.json")==PRED9, "E009 identity")
    src = read_json(F9/"input.json")
    for name in ("generate.json", "before.json", "after.json"):
        check(digest(F9/name)==src["custody_sha256"][name], name)
    gen = np.random.Generator(np.random.PCG64(0))
    gen.bit_generator.state = read_json(F9/"before.json")["before"]
    order = (210000000+gen.choice(90000000, size=40, replace=False, shuffle=True)).tolist()
    check(order==read_json(F9/"generate.json")["seeds"] and
          gen.bit_generator.state==read_json(F9/"after.json"), "E009 sampling")
    roles(cfg, [3,9], order)
    path = RECORDS/"E009/summary.json"
    check(digest(path)==SUM9, "E009 summary")
    d = read_json(path)
    check(read_json(F9/"verification.json")==d["receipt"], "E009 verification")
    files = restore(F9/"raw_tables", {k:v["sha256"] for k,v in d["files"].items()})
    files["summary.json"] = path.read_bytes()
    sys.path.insert(0, str(EX/"reviews/R019"))
    try:
        from accept_public import review
        result = review(files, SUM9, src["input_release"], PRED9)
    finally:
        sys.path.pop(0)
    check(result["passed_blocks"]==d["successes"] and
          result["recomputed_continuous_fields"]==55, "E009 incomplete")
    trials = files["blocks.csv"]
    return list(csv.DictReader(io.StringIO(trials.decode("ascii")))), d, {
        "trials.csv":trials, "summary.json":files["summary.json"]}


def seedset10():
    seed = bytes.fromhex((F10/"seed.hex").read_text("ascii"))
    check(len(seed)==32 and hashlib.sha256(seed).hexdigest()==read_json(F10/"draw.json")[
          "master_sha256"], "E010 sampling state")
    keys = set()
    i = 0
    while len(keys)<96:
        raw = hashlib.sha256(b"E010.v1/seed/"+seed+i.to_bytes(8,"big")).digest()
        k = int.from_bytes(raw[:4],"big")
        if k!=1701:
            keys.add(k)
        i += 1
    return sorted(keys)


def packed(rows):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode("ascii")


def restore10(cfg):
    check(digest(F10/"input.json")==INPUT10 and digest(F10/"prediction.json")==PRED10
          and (F10/"prediction.sha256").read_text("ascii").strip()==PRED10, "E010 identity")
    check(digest(F10/"raw_summary.json")==RAW10, "E010 raw report")
    raw = read_json(F10/"raw_summary.json")
    check(raw["input_sha256"]==INPUT10, "E010 input")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        restore(F10/"raw_tables",raw["table_sha256"],folder)
        put(folder/"summary.json",(F10/"raw_summary.json").read_bytes())
        sys.path.insert(0, str(F10))
        try:
            from decide import decide
            rows, detail, result = decide(folder, PRED10)
        finally:
            sys.path.pop(0)
    keys = seedset10()
    roles(cfg,[1701],keys)
    check(keys==[r["seed"] for r in rows], "E010 sample / table mismatch")
    ref = RECORDS/"E010"
    check(digest(ref/"summary.json")==SUM10, "E010 decision")
    close_tree(read_json(ref/"summary.json"), result, atol=0., rtol=1.e-12)
    for h, test in result["tests"].items():
        check(test["passed"] is read_json(ref/"summary.json")["tests"][h]["passed"], h)
    check(packed(detail)==(ref/"strata.csv").read_bytes(), "E010 strata")
    body = json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n"
    return rows, result, {"trials.csv": packed(rows), "strata.csv": packed(detail),
                          "summary.json":body.encode("ascii")}


def replay(cfg, target):
    rows, summary, files = {"E009":restore9, "E010":restore10}[cfg["id"]](cfg)
    ref = RECORDS/cfg["id"]
    check(files["trials.csv"]==(ref/"trials.csv").read_bytes(), "row digest mismatch")
    for path, data in files.items():
        put(Path(target)/path, data)
    print("Public tables only, exact trial rows. Byte-identical summary:",
          files["summary.json"]==(ref/"summary.json").read_bytes())
    return rows, summary
