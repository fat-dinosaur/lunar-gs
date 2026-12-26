"""E014-C supplemental evidence. Specific pre-read interruption, never a new claim.

The original attempt is permanently consumed. This module cannot issue, renew
or remove its claim, select a directory or a new receipt, or change eligibility.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import sys
from types import SimpleNamespace

from jackson_image.contract import clean, inventory, sha, require, checked, encode
from jackson_score.lock import published_set, ARCHIVE, APPROVAL, FREEZE, READINGS, STORE, put
from jackson_score.population import ROOT, observations, references
from delivery14 import CLAIM, TRIAL, review, rehearse
from audit_transport import bind_correction

SIGNED="dcc03488368a4b15d0b49a590751d392071d3fdd"
FROZEN="3fcf2ef240befaf32a4dbce34692d01078efffc294291f780a79a19a0d111226"
JOB="67c021d9295e1c1d00b8abecfd1489b54a3b475763988ccad436b836f6562b0b"
PRED="72c1ed873a874f37927100144b92c4cec20f476d2fb6836b6e5c81445d6a2488"
MIRROR="be375148f99a68680dd283cfc0bcaaeabbdee77b"
WITNESS="03815841369e70dec9a2e4a8da88be67ef42fdfb0ee8f7bd618a657ae6d66820"
APP="259538cf89820f929c693d93ea49f2dcd1dcbeb3e94dec32c6bdca221c0bccdb"
INITIAL="7b14a1ad3856e79ebb153d712f15354e2057f957ddd34d8e81b361e2da747164"
JOURNAL="c76abed4390feb39001d4fe5d3db8d2c6cc3291f4cc351e1a11aee22fb0fba44"
ARCH="9920f2e6dcf06b48dff391f48dd57742d46e819b6ebbe15ad986dcb3966b3ea2"
SECOND=CLAIM.with_name("E014-C.started.json")
INPUT=ROOT/"local/worktrees/custody14/local/next_rdr/opaque"
VERIFY=STORE/"metadata14.json"
CUSTODY=ARCHIVE.parent
PLAN=FREEZE.parent/"E014_补充.md"
LOG="journal.jsonl"


def original():
    require(not READINGS.exists() and not SECOND.exists(),"closed")
    require(checked(CLAIM,INITIAL)==checked(STORE/"consumed.json",INITIAL)==dict(
            approval_sha256=APP,prediction_sha256=PRED,signed_at=SIGNED,consumed=True),
            "different initial claim")
    bind_correction(SimpleNamespace(action="deliver",prediction=PRED,signed=SIGNED),rehearse)
    published_set(SIGNED,[FREEZE,APPROVAL,TRIAL])
    given=checked(APPROVAL,APP)
    obj,rows=review(FROZEN,JOB,PRED,MIRROR,WITNESS)
    trial=checked(TRIAL,given["rehearsal_sha256"])
    require(given==dict(**obj,authorized="one relative delivery for fixed point support",
                        rehearsal_sha256=sha(encode(trial))) and trial==rehearse(rows),
            "sealed approval or simulated results changed")
    _,eligible,order,_=observations(rows)
    require(len(eligible)==len(order)==3148,"denominator")
    return eligible,order


def combined_inventory(folder,items):
    """Names, normal file metadata, sizes and pinned journal only."""
    expected=[r["file"] for r in items]
    require(len(expected)==len(set(expected))==436 and LOG not in expected,"ambiguous inventory")
    inventory(folder,[*expected,LOG])
    for r in items:
        require(r["file"]==r["window"]+".bin" and
                clean(folder/r["file"]).stat().st_size==int(r["nbytes"]) in (256,512,768),
                "packet name or length")
    log=clean(folder/LOG)
    require(log.stat().st_size==122785,"journal size")
    journal=log.read_bytes()
    require(sha(journal)==JOURNAL,"journal bytes")
    return [json.loads(x) for x in journal.splitlines()]


def metadata():
    # archive_index.assemble consumes request events only. No rebuild() or check_local().
    require(sha(ARCHIVE.read_bytes())==ARCH,"changed index")
    sys.path.insert(0,str(CUSTODY))
    import archive_index as upkeep
    require(Path(upkeep.__file__).resolve()==CUSTODY/"archive_index.py","wrong index")
    items=upkeep.table(ARCHIVE.read_bytes())
    require(len({r["sha256"] for r in items})==436,"packet digests")
    folder=clean(INPUT)
    events=combined_inventory(folder,items)
    public=upkeep.public_index()
    index,attempts=upkeep.assemble(upkeep.registry(),events)
    require(upkeep.csv_bytes(index)==ARCHIVE.read_bytes() and
            upkeep.csv_bytes(attempts)==(CUSTODY/"archive_requests.csv").read_bytes(),
            "journal does not reproduce public custody")
    require([r["window"] for r in index]==list(public) and len(attempts)==437,
            "journal order")
    audit=encode(dict(id="E014-C",original_claim_sha256=INITIAL,approval_sha256=APP,
                      archive_sha256=ARCH,journal_sha256=JOURNAL,names=437,
                      packet_files=436,requests=len(attempts),packet_contents_opened=False,
                      required_bytes=sum(int(r["nbytes"]) for r in items),
                      actual_difference=[LOG],phase="before supplemental read",
                      source_sha256=sha(Path(__file__).read_bytes()),
                      plan_sha256=sha(PLAN.read_bytes())))
    return audit,items


def consume(path,raw):
    with clean(path).open("xb") as f:
        require(f.write(raw)==len(raw),"short receipt")
        f.flush()
        os.fsync(f.fileno())
    require(path.read_bytes()==raw,"receipt not persisted")


def supplemental_read(items,eligible,extract):
    # Same 436 packet bytes as the original archive, no lookup by a new orbit or key.
    folder=clean(INPUT)
    packet={}
    for r in items:
        name=r["window"]
        require(name not in packet and r["file"]==name+".bin","identity")
        raw=clean(folder/r["file"]).read_bytes()
        require(len(raw)==int(r["nbytes"]) and sha(raw)==r["sha256"],"packet identity")
        packet[name]=raw
    require(len(packet)==436 and sum(map(len,packet.values()))==259840,"delivery bytes")
    return extract(packet,eligible)


def main():
    parser=ArgumentParser(allow_abbrev=False)
    cmd=parser.add_subparsers(dest="action",required=True)
    cmd.add_parser("precheck")
    s=cmd.add_parser("continue-once",allow_abbrev=False)
    s.add_argument("published")
    s.add_argument("audit_pin")
    args=parser.parse_args()
    eligible,order=original()
    from next_delivery import extract
    require(Path(sys.modules["next_delivery"].__file__).resolve()==
            ROOT/"04_月球数据/next_delivery/__init__.py","unexpected extractor")
    raw,items=metadata()
    if args.action=="precheck":
        print("metadata only",put(VERIFY,raw))
        return
    require(sha(raw)==args.audit_pin and raw==VERIFY.read_bytes(),"unannounced inventory")
    published_set(args.published,[PLAN,VERIFY,STORE/"incident.md",STORE/"consumed.json",
        STORE/"supplement14.py",STORE/"test_supplement14.py",CUSTODY/"archive_index.py",
        CUSTODY/"archive.py",CUSTODY/"archive_requests.csv",ARCHIVE])
    require(not READINGS.exists() and not SECOND.exists() and
            sha(CLAIM.read_bytes())==INITIAL,"closed")
    state=encode(dict(id="E014-C",continued_at=args.published,inventory_sha256=args.audit_pin,
                      consumed=True,original_claim_sha256=INITIAL))
    consume(SECOND,state)
    prepared=supplemental_read(items,eligible,extract)
    _,why=references(order,eligible,prepared)
    receipt=dict(id="E014",analysis="E014-C",original_process="inventory_failed_before_packet_read",
                 approval_sha256=APP,signed_at=SIGNED,claim_sha256=INITIAL,continuation=json.loads(state),
                 continuation_sha256=sha(state),n=len(prepared),reasons=why,references=prepared)
    print("E014-C",put(READINGS,encode(receipt)),why)


if __name__=="__main__":
    main()
