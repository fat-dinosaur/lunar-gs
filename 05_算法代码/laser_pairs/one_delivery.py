"""E008 custodian. The only RDR access is after a durable, verified, all-site reservation."""
import argparse
from datetime import datetime,timezone,timedelta
import os
import subprocess

from receipt import (ROOT,BASE,CHECK,WITNESS,LOCK,PRED,RELEASE,c,config,
                     environment,sha,file_digest,require,read,encode,
                     review,seal_for,grant_fields,open_predictions,layout,write_new)
from population import relative,check_reference
from contrasts import summaries
from robust import sensitivity

CLAIM=ROOT/"local/claims/E008_LOLARDR_V104_219_612_1266.json"
SOURCE=ROOT/"local/worktrees/01/local/lunokhod_raw"
OUT=BASE/"measurement_release"
REHEARSAL=CHECK/"precheck.json"


def utc():
    return datetime.now(timezone.utc)


def git(*args):
    return subprocess.run(["git","-C",str(ROOT),"--no-replace-objects",*args],
                          capture_output=True,check=True).stdout


def approved(pin,head,witness):
    if CLAIM.exists() or OUT.exists() or RELEASE.exists():
        raise FileExistsError("comparison already reserved")
    if (git("rev-parse","HEAD").decode().strip()!=head or
            git("rev-parse","origin/main").decode().strip()!=head or
            git("ls-remote","origin","refs/heads/main").decode().split()!=[head,"refs/heads/main"]):
        raise ValueError("published revision")
    if git("status","--porcelain","--untracked-files=normal").strip():
        raise ValueError("clean tree required")
    job,records,(views,flags,states)=open_predictions(pin)
    previous=review(pin,job)
    git("merge-base","--is-ancestor",previous,head)
    require(previous!=head and file_digest(WITNESS)==witness,"review did not follow predictions")
    pre=read(REHEARSAL)
    require(pre["study"]=="E008" and pre["predictions"]==pin and pre["witness"]==witness
            and pre["job"]==job and pre["checks"]==["complete_if_delivered","all_missing"]
            and pre["freeze"]==file_digest(LOCK),"preflight")
    for p,rev in [(LOCK,head),(WITNESS,head),(REHEARSAL,head),(PRED/"prediction.json",previous)]:
        require(git("show",rev+":"+p.relative_to(ROOT).as_posix())==p.read_bytes(),"Git binding")
    return views,flags,states


def reserve(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    require(path.read_bytes()==data,"claim not durable")


def packet_bytes(reader):
    # Names, offsets and whole-window digests are frozen by the separate position-only controller.
    blocks=[]
    for w in reader.plan.windows:
        path=c.clean(SOURCE/w.name)
        require(path.parent==SOURCE.resolve() and path.name==w.name and path.stat().st_size==w.size,
                "window identity")
        data=path.read_bytes()
        require(sha(data)==w.digest,"RDR window SHA-256")
        blocks.append((w.name,data))
    require(len(blocks)==219 and sum(len(d) for _,d in blocks)==156672,"RDR closed population")
    return tuple(blocks)


def release(pin,head,witness):
    views,flags,states=approved(pin,head,witness)
    reader=layout()[0]
    env=environment()
    info=grant_fields(pin,env,head,flags)
    seal=seal_for(pin,env)
    request=reader.request(seal,flags)
    start=utc()
    end=start+timedelta(minutes=10)
    info.update(issued_utc=start.isoformat(),expires_utc=end.isoformat(),
                precheck_sha256=file_digest(REHEARSAL))
    grant=encode(info)
    reserve(CLAIM,grant)
    write_new(OUT/"claim.json",info)
    stamp=utc()
    saved=CLAIM.read_bytes()
    expected=grant_fields(pin,env,head,flags)
    def verify(q,g):
        return bool(q==request and sha(q)==info["request_sha256"] and g==grant==saved and
                    start<=stamp<end and all(info[k]==v for k,v in expected.items()) and
                    info["state"]=="consumed" and info["revoked"] is False)
    require(verify(request,grant),"authorization")
    packets=packet_bytes(reader)
    stamp=utc()
    require(verify(request,grant) and CLAIM.read_bytes()==grant,"authorization expired or revoked")
    private=reader.deliver(seal=seal,rows=flags,packets=packets,receipt=grant,verify=verify)
    require(private.stop is None and private.receipt_sha256==sha(grant)
            and private.request_sha256==sha(request),"internal delivery failed")
    rel=relative(private)
    del private,packets
    # This independent derived artifact contains no absolute radius or arbitrary orbit zero point.
    sheet=dict(study="E008",origin="NASA PDS LRO-L-LOLA-3-RDR-V1.0",doi="10.17189/1520652",
               modification="Nominated keys only. Subtracted first eligible reading per station. Integer mm.",
               records=rel)
    ref_hash=write_new(OUT/"relative.json",sheet)
    y=check_reference(flags,rel)
    trials,base=summaries(views,y,states,rel)
    base["sensitivity"]=sensitivity(views,y,base)
    first=write_new(OUT/"first_summary.json",base)
    h=write_new(OUT/"release.json",dict(study="E008",prediction_sha256=pin,freeze_sha256=file_digest(LOCK),
                    claim_sha256=sha(grant),derivative_sha256=ref_hash,summary_sha256=first,
                    trials_sha256=sha(encode(trials)),witness_sha256=witness,n=len(trials)))
    print("E008 reservation and first comparison complete",h)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for k in ("pin","head","witness"):
        cli.add_argument("--"+k,required=True)
    release(**vars(cli.parse_args()))
