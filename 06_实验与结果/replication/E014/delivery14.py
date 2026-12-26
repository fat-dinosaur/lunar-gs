"""E014 controller only. Receipt review, synthetic rehearsal and single-use transfer."""
from argparse import ArgumentParser
from collections import Counter
import csv
import os
from pathlib import Path
import sys

from jackson_image.contract import sha, encode, checked, clean, pin, inventory, require
from jackson_score.population import ROOT, STORE, public, observations, references
from jackson_score.lock import (ARCHIVE, APPROVAL, READINGS, SEAL, REVIEW, FREEZE,
                   preflight, published_set, put, read)
from rehearsal14 import rehearse
from audit_transport import bind_correction

WORK=ROOT/"local/external/E014"
STAGED=WORK/"image_run"/"out"
CLAIM=ROOT/"local/claims/E014.json"
TRIAL=STORE/"rehearsal.json"
WITNESS=REVIEW/"review.json"


def binding(freeze,job,prediction):
    lock,gate=preflight(pin(freeze))
    index,rows=public(SEAL,pin(prediction))
    require(index["job_sha256"]==pin(job) and index["job"]["freeze_sha256"]==freeze and
            index["job"]["prediction"]==lock["prediction"],"job mismatch")
    return dict(id="E014",freeze_sha256=freeze,job_sha256=job,
                prediction_sha256=prediction),rows


def review(freeze,job,prediction,revision,digest):
    link,rows=binding(freeze,job,prediction)
    published_set(revision,[FREEZE])
    raw=clean(WITNESS).read_bytes()
    require(sha(raw)==pin(digest) and len(raw)<8_000_000,"unrecognized review")
    r=read(WITNESS)
    require(all(r[k]==v for k,v in link.items() if k!="id") and r["study"]=="E014"
            and r["public_mirror"] is True and r["n"]==len(rows)==436 and
            r["status"]=="unapproved" and r["status_counts"]==dict(Counter(
                x["result"]["status"] for x in rows)),"incomplete signed-input review")
    require(all(v["receipt_sha256"]==sha(encode(x)) for x,v in zip(rows,r["reviews"],strict=True)),
            "different review order")
    primary=("identity.py","logic.py","discs.py","horizontal.py","support.py","witness.py",
             "pins.json","PLAN.md")
    require({name:sha((REVIEW/name).read_bytes()) for name in primary}==r["verifier_sha256"],
            "changed verifier")
    return dict(**link,published_at=revision,review_sha256=digest,
                phase_counts=r["phase_counts"],status_counts=r["status_counts"],
                n=r["n"],reviewer="R041"),rows


def approve(args):
    require(not CLAIM.exists() and not READINGS.exists(),"already consumed")
    obj,rows=review(args.freeze,args.job,args.prediction,args.published,args.witness)
    proof=encode(rehearse(rows))
    put(TRIAL,proof)
    state=dict(**obj,authorized="one relative delivery for fixed point support",
               rehearsal_sha256=sha(proof))
    print("approval",put(APPROVAL,encode(state)))


def read_once(folder):
    # No path probes until the irrevocable on-disk marker exists.
    folder=clean(folder)
    require(sha(ARCHIVE.read_bytes())=="9920f2e6dcf06b48dff391f48dd57742d46e819b6ebbe15ad986dcb3966b3ea2",
            "different custody inventory")
    with ARCHIVE.open(encoding="utf8",newline="") as f:
        items=list(csv.DictReader(f))
    require(len(items)==436 and len({r["sha256"] for r in items})==436,"window identity")
    inventory(folder,[r["file"] for r in items])
    packet={}
    for r in items:
        window=r["window"]
        require(r["file"]==window+".bin" and window not in packet,"invalid custody name")
        item=clean(folder/r["file"])
        require(item.stat().st_size==int(r["nbytes"]) in (256,512,768),"record length")
        raw=item.read_bytes()
        require(sha(raw)==r["sha256"],"packet identity")
        packet[window]=raw
    require(sum(map(len,packet.values()))==259840,"delivery bytes")
    return packet


def deliver(args):
    require(args.confirm_single_use and args.packet_dir.is_absolute(),"unconfirmed delivery")
    require(not READINGS.exists() and not CLAIM.exists(),"forbidden duplicate")
    published_set(args.signed,[FREEZE,APPROVAL,TRIAL])
    given=checked(APPROVAL,pin(args.approval))
    obj,rows=review(args.freeze,args.job,args.prediction,args.published,args.witness)
    trial=checked(TRIAL,given["rehearsal_sha256"])
    require(given==dict(**obj,authorized="one relative delivery for fixed point support",
                        rehearsal_sha256=sha(encode(trial))) and trial==rehearse(rows),
            "approval mismatch")
    _,eligible,order,_=observations(rows)
    from next_delivery import extract
    require(Path(sys.modules["next_delivery"].__file__).resolve()==
            ROOT/"04_月球数据/next_delivery/__init__.py","unexpected extractor")
    CLAIM.parent.mkdir(exist_ok=True,parents=True)
    state=encode(dict(approval_sha256=args.approval,signed_at=args.signed,
                      prediction_sha256=args.prediction,consumed=True))
    with clean(CLAIM).open("xb") as f:
        require(f.write(state)==len(state),"failed claim")
        f.flush()
        os.fsync(f.fileno())
    require(CLAIM.read_bytes()==state,"incomplete claim")
    prepared=extract(read_once(args.packet_dir),eligible)
    _,why=references(order,eligible,prepared)
    receipt=dict(id="E014",approval_sha256=args.approval,signed_at=args.signed,
                 claim_sha256=sha(state),n=len(prepared),reasons=why,references=prepared)
    print("relative receipt",put(READINGS,encode(receipt)),why)


def main():
    p=ArgumentParser(allow_abbrev=False)
    commands=p.add_subparsers(dest="action",required=True)
    for action in ("approve","deliver"):
        q=commands.add_parser(action,allow_abbrev=False)
        for name in ("freeze","job","prediction","published","witness"):
            q.add_argument("--"+name,required=True)
        if action=="deliver":
            q.add_argument("--signed",required=True)
            q.add_argument("--approval",required=True)
            q.add_argument("--packet-dir",required=True,type=Path)
            q.add_argument("--confirm-single-use",action="store_true")
    args=p.parse_args()
    bind_correction(args, rehearse)
    if args.action=="approve":
        approve(args)
    else:
        deliver(args)


if __name__=="__main__":
    main()
