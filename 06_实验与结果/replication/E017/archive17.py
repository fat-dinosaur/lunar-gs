"""Recompute all registered E017 metrics, including the finite-step truth ablations."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from lunargs.records import ROOT, EX, RECORDS, digest, verify_record, read_json

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(ROOT/"05_算法代码/psf_study")]
from analyse17 import compute, read, require
from tabular import restore, put


def replay(cfg,target):
    rec=verify_record(RECORDS/"E017")
    receipt=read_json(HERE/"receipt.json")
    require(cfg["registration"]=="05_算法代码/psf_study/design.md","wrong protocol")
    target.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=target) as d:
        src=Path(d)/"grid"
        out=Path(d)/"stats"
        restore(HERE/"raw_tables",receipt["outputs"],src)
        put(src/"receipt.json",(HERE/"receipt.json").read_bytes())
        compute(src,out)
        for name,there in (("summary.json","summary.json"),("steps.csv","trials.csv")):
            require(digest(out/name)==rec["outputs"][there],"score drift: "+name)
            put(target/there,(out/name).read_bytes())
    print("E017: verified 23,760 forward rows, 330 finite differences and 3,960 steps")
    return read(target/"trials.csv"),read_json(target/"summary.json")
