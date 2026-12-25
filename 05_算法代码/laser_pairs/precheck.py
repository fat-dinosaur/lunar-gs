"""Exercise E008 scoring with artificial ranges and public predictions, before any delivery."""
from argparse import ArgumentParser
from receipt import (open_predictions, review, write_new, CHECK, WITNESS, LOCK, sha, encode,
                     require, file_digest)
from population import check_reference
from contrasts import summaries
from robust import sensitivity


def fixture(flags, missing):
    first={}
    for i,f in enumerate(flags):
        flags_here=list(f.flags) or (["radius_missing"] if missing else [])
        val=None
        if not flags_here:
            val=(i*433+11)%2113
            val-=first.setdefault(f.site,val)
        yield dict(key=f.key,flags=flags_here,relative_mm=val)


def exercise(views,flags,states):
    cases={}
    for name,missing in [("complete_if_delivered",False),("all_missing",True)]:
        rows=list(fixture(flags,missing))
        y=check_reference(flags,rows)
        trials,q=summaries(views,y,states,rows)
        q["sensitivity"]=sensitivity(views,y,q)
        require(len(trials)==2579 and len(rows)==1266,"full denominator")
        for k in ("same","cross"):
            for a in q["edges"][k].values():
                expected=0 if missing else a["eligible"]
                require(a["evaluated"]==expected and (a["full"] is not None)==(a["n"]==expected),
                        "unexpected support")
                require((a["conditional"]["gain_m"]["inverse"] is None)==(expected==0),"absence")
        cases[name]=dict(trials_sha256=sha(encode(trials)),summary_sha256=sha(encode(q)),
                         references=q["reference_available"],edges=len(trials))
    return cases


def rehearse(pin):
    job,_,(views,flags,states)=open_predictions(pin)
    previous=review(pin,job)
    cases=exercise(views,flags,states)
    return dict(study="E008",predictions=pin,witness=file_digest(WITNESS),job=job,
                freeze=file_digest(LOCK),checks=list(cases),reference="artificial only",
                prediction_revision=previous,cases=cases)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("pin")
    print("E008 post-prediction rehearsal",write_new(CHECK/"precheck.json",rehearse(parser.parse_args().pin)))
