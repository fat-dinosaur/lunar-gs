"""Audit E008 public JSON receipts without inspecting sensor arrays or altimetry."""
import importlib.metadata
from pathlib import Path
import platform
import re
import sys
from population import (HERE,ROOT,EX,DATA,SITE,BASE,LOCK,PRED,RELEASE,CHECK,c,encode,
                        file_digest,sha,require,read,layout,collect)
from lunokhod_delivery import Seal
from prediction_stage import source_list,inputs,passage
from lunargs.records import config

TRIAL="E008"
RUN_ID="E008_LUNOKHOD2_2_first"
REVIEW=CHECK/"review.json"
WITNESS=CHECK/"witness.json"
SCORE_RANGE="RADIUS_i only on eligible keys, local memory"
PURPOSE="Compare relative terrain at predeclared laser footprints and report failures"
OUTPUT="Public differences relative to a local station anchor, no raw radii or absolute elevations"


def pin40(s):
    require(type(s) is str and re.fullmatch(r"[0-9a-f]{40}",s),"revision")
    return s


def environment():
    versions={x:importlib.metadata.version(x) for x in ("numpy","scipy")}
    return dict(python=platform.python_version(),system=platform.system(),libraries=versions)


def verify_rules():
    q=read(LOCK)
    require(q["id"]==TRIAL and q["prediction"]==source_list(ROOT)
            and q["assets_sha256"]==sha(encode(inputs(ROOT))),"implementation")
    p=ROOT/q["gate"]["summary"]
    require(file_digest(p)==q["gate"]["summary_sha256"],"admission")
    passage(q["gate"],read(p))
    for path,h in q["scoring"].items():
        require((ROOT/path).resolve().is_relative_to(ROOT) and file_digest(ROOT/path)==h,"source changed "+path)
    return q


def open_predictions(pin):
    frozen=verify_rules()
    m,rows=c.read_seal(PRED,pin)
    job=m["job"]
    require(job["freeze_sha256"]==file_digest(LOCK) and job["prediction"]==frozen["prediction"]
            and job["assets"]==inputs(ROOT) and job["gate"]=={
                k:frozen["gate"][k] for k in ("summary_sha256","prediction_sha256")},"job")
    return m["job_sha256"],rows,collect(rows)


def review(pin,job):
    w=read(WITNESS)
    require(w["study"]==TRIAL and w["approved"] is True and w["n"]==219 and
            w["prediction_sha256"]==pin and w["freeze_sha256"]==file_digest(LOCK)
            and w["job_sha256"]==job and w["review_sha256"]==file_digest(REVIEW),"witness")
    return pin40(w["revision"])


def seal_for(pin,env):
    impl=sha(encode(dict(scoring=read(LOCK)["scoring"],environment=env)))
    return Seal(c.pin(pin),file_digest(LOCK),impl,RUN_ID)


def grant_fields(pin,env,head,flags):
    reader=layout()[0]
    seal=seal_for(pin,env)
    request=reader.request(seal,flags)
    return dict(study=TRIAL,run_id=RUN_ID,published=pin40(head),issuer="00",
                scope=SCORE_RANGE,purpose=PURPOSE,derivative_policy=OUTPUT,
                request_sha256=sha(request),implementation_sha256=seal.implementation_sha256,
                environment=env,freeze_sha256=seal.rules_sha256,prediction_sha256=pin,
                witness_sha256=file_digest(WITNESS),windows=219,keys=1266,
                eligible=sum(not f.flags for f in flags),
                state="consumed",revoked=False)


def write_new(path,obj):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    return c.write(path,encode(obj))
