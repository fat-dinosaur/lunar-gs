"""Reduce published E008 predictions and relative differences only. No sensor access."""
from datetime import datetime,timedelta,timezone

from population import ROOT, PRED, LOCK, RELEASE, CHECK, check_reference
from receipt import (WITNESS, REVIEW, config, open_predictions, review, grant_fields, c, encode,
                     file_digest, require, read, sha)
from contrasts import summaries
from robust import sensitivity
from lunargs.records import close_tree,write_result


def attest(claim,pin,witness,flags,previous,job):
    pre=CHECK/"precheck.json"
    record=read(pre)
    require(record["study"]=="E008" and record["witness"]==witness
            and record["predictions"]==pin and record["prediction_revision"]==previous
            and record["freeze"]==file_digest(LOCK) and record["job"]==job
            and record["checks"]==["complete_if_delivered","all_missing"],"rehearsal")
    start=datetime.fromisoformat(claim["issued_utc"])
    end=datetime.fromisoformat(claim["expires_utc"])
    require(start.tzinfo==timezone.utc and end.tzinfo==timezone.utc
            and end-start==timedelta(minutes=10) and claim["published"]!=previous,"grant window")
    expected=grant_fields(pin,claim["environment"],claim["published"],flags)
    expected.update(issued_utc=start.isoformat(),expires_utc=end.isoformat(),
                    precheck_sha256=file_digest(pre))
    require(encode(expected)==encode(claim),"invalid request approval")


def calculate(views,flags,states,sheet):
    require(sheet["study"]=="E008" and sheet["origin"]=="NASA PDS LRO-L-LOLA-3-RDR-V1.0"
            and sheet["doi"]=="10.17189/1520652"
            and sheet["modification"]=="Nominated keys only. Subtracted first eligible reading per station. Integer mm.",
            "unknown relative reference product")
    data=sheet["records"]
    ref=check_reference(flags,data)
    rows,summary=summaries(views,ref,states,data)
    summary["sensitivity"]=sensitivity(views,ref,summary)
    return rows,summary


def replay(cfg,out):
    require(cfg==config("E008"),"configuration changed")
    release=RELEASE/"release.json"
    index=read(release)
    require(index["study"]=="E008" and index["n"]==2579,"E008 manifest")
    pin=c.pin(index["prediction_sha256"])
    job,_,(views,flags,states)=open_predictions(pin)
    previous=review(pin,job)
    first=RELEASE/"first_summary.json"
    paths={"freeze_sha256":LOCK,"witness_sha256":WITNESS,"summary_sha256":first,
           "claim_sha256":RELEASE/"claim.json","derivative_sha256":RELEASE/"relative.json"}
    for tag,p in paths.items():
        require(c.pin(index[tag])==file_digest(p),"release digest "+tag)
    attest(read(paths["claim_sha256"]),pin,index["witness_sha256"],flags,previous,job)
    rows,q=calculate(views,flags,states,read(paths["derivative_sha256"]))
    require(sha(encode(rows))==c.pin(index["trials_sha256"]),"trial arithmetic changed")
    exact=sha(encode(q))==index["summary_sha256"]
    if not exact:
        close_tree(read(first),q,atol=1.e-9,rtol=1.e-11)
    lock=read(LOCK)
    inputs=[release,REVIEW,CHECK/"precheck.json",*paths.values(),*PRED.glob("*.json"),
            ROOT/lock["gate"]["summary"],*(ROOT/p for p in (*lock["prediction"],*lock["scoring"]))]
    write_result(cfg,rows,q,out,sorted(set(inputs)),extra=dict(stage="public-reduction",
                 source="NASA PDS LRO LOLA RDR v1 and LROC NAC CDR",
                 frame="MOON_ME_DE421",reference_radius_m=1737400,
                 first_summary_identical=exact,prediction_sha256=pin,release_sha256=file_digest(release)))
    return rows,q
