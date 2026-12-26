"""Re-evaluate E014-C only from published relative references. No custody interface."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import sys

from lunargs.records import RECORDS, ROOT, digest, read_json, verify_record
sys.path.insert(0,str(ROOT/"05_算法代码"))
from jackson_score.lock import READINGS, STORE, put
from jackson_score.score_public import tables
from jackson_image.contract import sha, encode, require
from pressure14 import ASSET, unpack
from official14 import formal


def replay(cfg,target):
    rec=verify_record(RECORDS/"E014")
    args=rec["run"]
    pin=args["relative_sha256"]
    receipt=read_json(READINGS)
    require(digest(READINGS)==pin and cfg["id"]=="E014" and
            receipt["analysis"]==args["analysis"]=="E014-C" and
            receipt["original_process"]=="inventory_failed_before_packet_read" and
            digest(STORE/"consumed.json")==receipt["claim_sha256"] and
            receipt["continuation"]["original_claim_sha256"]==receipt["claim_sha256"] and
            receipt["continuation"]["inventory_sha256"]==digest(STORE/"metadata14.json") and
            sha(encode(receipt["continuation"]))==receipt["continuation_sha256"],
            "missing or different deviation")
    target.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=target) as tmp:
        out=Path(tmp)/"public"
        pressure=None
        if ASSET.exists():
            pressure=Path(tmp)/"pressure"
            unpack(pressure,args["pressure_zip_sha256"])
        stats=tables(pin,out,pressure)
        put(out/"official.json",encode(formal(pin)))
        for k,h in {**rec["outputs"],**args["extras"]}.items():
            require(digest(RECORDS/"E014"/k)==h,"stored result "+k)
            if k=="horizontal.json" and pressure is None:
                print("E014-C: optional pressure14.zip absent, horizontal table hash only")
                continue
            require(digest(out/k)==h,"different recomputed bytes: "+k)
            put(target/k,(out/k).read_bytes())
    with (target/"trials.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    print("E014-C: synthetic-gate record, references, 7 exact pairs, frame and channel checked")
    if pressure is not None:
        print("436 pressure tables and horizontal diagnostics also checked")
    return rows,stats
