"""Replay E014 public estimates. The charge, weights and masks are fixed."""
import argparse
from pathlib import Path
import json
from tempfile import TemporaryDirectory

from jackson_image.contract import checked, encode, sha, require, pin
from .lock import (APPROVAL, READINGS, FREEZE, SEAL, read, preflight, put, rel)
from .population import public, observations, references, ROOT, STORE
from .score import score


def evaluate(expected):
    receipt=checked(READINGS,pin(expected))
    approval=checked(APPROVAL,receipt["approval_sha256"])
    lock,gate=preflight(approval["freeze_sha256"])
    require(approval["n"]==436 and approval["reviewer"]=="R041" and receipt["id"]=="E014"
            and receipt["n"]==3148,"study receipt")
    index,rows=public(SEAL,approval["prediction_sha256"])
    require(index["job_sha256"]==approval["job_sha256"]
            and index["job"]["freeze_sha256"]==approval["freeze_sha256"]
            and index["job"]["prediction"]==lock["prediction"],"image job")
    _,eligible,order,_=observations(rows)
    records=receipt["references"]
    refs,why=references(order,eligible,records)
    require(receipt["reasons"]==why,"reference turnover")
    trials,summary,strata=score(rows,records,gate["extension_pass"])
    from jackson_channel import channel_summary
    sensitivity=channel_summary(rows,refs)
    summary.update(prediction_sha256=approval["prediction_sha256"],references_sha256=expected,
                   scoring_sha256=sha(encode(lock["scoring"])))
    return trials,summary,strata,sensitivity,rows,refs


def tables(expected,folder,pressure_root=None):
    from lunargs.records import write_csv
    trials,summary,strata,sensitivity,rows,refs=evaluate(expected)
    with TemporaryDirectory() as root:
        for name,table in (("trials",trials),("strata",strata)):
            f=Path(root)/(name+".csv")
            write_csv(f,table)
            put(folder/f.name,f.read_bytes())
    put(folder/"summary.json",encode(summary))
    put(folder/"channel.json",encode(sensitivity))
    if pressure_root is not None:
        from jackson_shift import shift_summary
        data=shift_summary(pressure_root,rows,refs)
        put(folder/"horizontal.json",encode(data))
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("references_sha256")
    parser.add_argument("out",type=Path)
    parser.add_argument("--pressure-root",type=Path)
    args=parser.parse_args()
    x=tables(args.references_sha256,args.out,args.pressure_root)
    print(x["primary"]["net_m"],x["primary"]["coverage"],x["primary"]["passes"],x["secondary"])
