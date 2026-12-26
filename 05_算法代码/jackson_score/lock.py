"""Seal E014 source versions before staging any real CDR image."""
import json
import subprocess
from pathlib import Path
from jackson_image.contract import encode, sha, pin, require, checked
from .population import ROOT, EX, REGION, PROTOCOL, STORE

FREEZE=EX/"protocols/E014_sources.json"
REVIEW=EX/"reviews/R041"
GATE=EX/"replication/E014_phantoms"
ALG=ROOT/"05_算法代码"
ARCHIVE=REGION.parent/"next_rdr"/"archive.csv"
SCORE=Path(__file__).resolve().parent
SEAL=STORE/"sealed"
READINGS=STORE/"references.json"
APPROVAL=STORE/"approval.json"


def put(path,raw):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        require(path.read_bytes()==raw,"existing record differs")
    else:
        with path.open("xb") as f:
            require(f.write(raw)==len(raw),"short write")
    return sha(raw)


def read(path):
    return json.loads(path.read_bytes())


def rel(p):
    return p.relative_to(ROOT).as_posix()


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),"--no-replace-objects",*args])


def files():
    paths=[ARCHIVE,PROTOCOL,PROTOCOL.with_name("E014_实施.md"),ALG/"jackson_image/contract.py",
           ALG/"jackson_image/verify_public.py",REVIEW/"pins.json",REVIEW/"PLAN.md",
           ALG/"jackson_shift/PLAN.md",ALG/"jackson_channel/PROTOCOL.md",
           *(REGION/f"{x}.csv" for x in ("centers","spots","edges"))]
    for folder in (SCORE,ALG/"jackson_shift",ALG/"jackson_channel",REVIEW,
                   REGION.parent/"next_delivery"):
        paths.extend(folder.glob("*.py"))
    return {rel(p):sha(p.read_bytes()) for p in sorted(set(paths))}


def verify_repo(rev,paths):
    import re
    require(re.fullmatch("[a-f0-9]{40}",rev),"invalid revision")
    remote=git("ls-remote","origin","refs/heads/main").decode().split()
    require(len(remote)==2 and remote[1]=="refs/heads/main","missing main")
    git("merge-base","--is-ancestor",rev,remote[0])
    for p in paths:
        require(git("show",rev+":"+rel(p))==p.read_bytes(),"not published: "+rel(p))


def published_set(rev,paths):
    verify_repo(rev,paths)
    # All files in the committed directory must agree with the pinned seal.
    named=git("ls-tree","-rz",rev,"--",rel(SEAL)).split(b"\0")
    objects={line.split(b"\t",1)[1].decode():line.split()[2].decode() for line in named if line}
    import hashlib
    def blob(p):
        data=p.read_bytes()
        return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    require(objects=={rel(p):blob(p) for p in SEAL.iterdir()},"public seal directory mismatch")


def preflight(freeze):
    lock=checked(FREEZE,pin(freeze))
    require(lock["scoring"]==files(),"changed appraisal inputs")
    gate=lock["gate"]
    passage=checked(ROOT/gate["summary"],gate["summary_sha256"])
    require(passage["proceed"] is True and passage["n"]==5 and passage["qualified"]>=4
            and passage["dangerous"]==0 and gate["prediction_sha256"]==passage["prediction_sha256"],
            "failed artificial admission")
    return lock,passage


def freeze():
    from jackson_stage import prediction_stage as stage
    gate=GATE/"report/summary.json"
    report=read(gate)
    sources=stage.source_list(ROOT)
    assets=sha(encode(stage.inputs(ROOT)))
    require(len(sources)==72 and sha(encode(sources))==
            "0bfc31e1e66dcb683fa44a7a8acc3fb7d12716c9865a778946de532d4f01aea4","wrong prediction code")
    require(assets=="20428d766f9d9ebfe6fa50f04beb87659e567b50c4031209234b9d8e15087bca",
            "wrong asset inventory")
    p=pin((GATE/"prediction.sha256").read_text().strip())
    require(p==sha((GATE/"prediction.json").read_bytes())==report["prediction_sha256"]
            and p=="4334e9ef45ec3a734fce7f463bfd2782f6babf050e61d5ee317bd5c86fc6137f",
            "gate prediction commitment")
    h=sha(gate.read_bytes())
    require(h=="cb241e908f132c01baf450089bf0dc7514db58faf028f3ea6527ec59a292946f","gate results")
    for name,d in report["artifacts"].items():
        require(sha((gate.parent/(name+".csv")).read_bytes())==d,"gate table mismatch")
    lock=dict(id="E014",prediction=sources,assets_sha256=assets,scoring=files(),
              gate=dict(summary=rel(gate),summary_sha256=h,prediction_sha256=p))
    require(not git("status","--porcelain","--",*set((*sources,*lock["scoring"]))),
            "uncommitted frozen items")
    digest=put(FREEZE,encode(lock))
    preflight(digest)
    stage.admission(ROOT,digest)
    print("verified",len(lock["scoring"]),digest)


if __name__=="__main__":
    freeze()
