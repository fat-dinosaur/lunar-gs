"""One-window dispatcher. Runs with only anonymized vectors and an explicit code copy."""
from argparse import ArgumentParser
from pathlib import Path
import json
import chord18
import sys

import numpy as np

from psf_batch.public import require, encode, sha, open_inputs
import psf_displacement as dual
import psf_motion_cone as cone
import psf_proposals as proposals


def put(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_name(path.name+".part")
    require(not path.is_symlink() and not temp.is_symlink(),"unexpected link")
    if path.exists():
        require(path.read_bytes()==data and not temp.exists(),"different replay")
        return
    previous=temp.read_bytes() if temp.exists() else b""
    require(data.startswith(previous),"different interrupted output")
    with temp.open("ab" if previous else "wb") as f:
        f.write(data[len(previous):])
    require(temp.read_bytes()==data,"write mismatch")
    temp.rename(path)


def source(root):
    paths=sorted((root/"code").rglob("*"))
    require(all(not p.is_symlink() for p in paths),"code link")
    return {p.relative_to(root).as_posix():sha(p.read_bytes()) for p in paths if p.is_file()}


def verify(root,pin):
    b=(root/"job.json").read_bytes()
    require(sha(b)==pin and not root.is_symlink(),"unexpected input")
    j=json.loads(b)
    require(j["schema"]=="E018.isolated.1" and j["prediction"]==source(root)
            and type(j["dev"]) is bool,"unsealed predictor")
    require({p.name for p in root.iterdir()}<=
            {"job.json","images","code","output","prediction.json","prediction.json.part"},
            "unexpected top-level file")
    reader=open_inputs(root/"images",j["image_pin"],group_count=j["groups"],dev=j["dev"])
    return j,reader


def predict(y,z,eps):
    """No access to group, counterpart window, texture, RNG or hidden displacement."""
    v=proposals.diagnose(y,z,eps)
    p={k:dict(estimate=float(t["estimate"]),status=t["status"]) for k,t in v.items()}
    a=list(map(float,cone.interval(y,z,eps)))
    cert=dual.certify(y,z,eps)
    require(tuple(cert["interval"])==dual.verify(y,z,eps,cert),"unverified LP")
    return dict(proposals=p,cone=a,chord=list(chord18.interval(y,z,eps)),dual=cert)


def check(raw):
    value=json.loads(raw)
    require(encode(value)==raw and set(value)=={"v","input_sha256"},"record")
    v=value["v"]
    require(set(v)=={"dual","cone","chord","proposals"} and
            set(v["proposals"])==set(proposals.METHODS),"methods")
    for row in v["proposals"].values():
        require(row["status"] in ("weak_gradient","ok","ambiguous","flat","numerical_failure",
                                  "collocation_failed") and -.5<=row["estimate"]<=.5,"proposal")
    for lo,hi in (v["cone"],v["chord"],v["dual"]["interval"]):
        require(-.5<=lo<=hi<=.5,"interval")
    return value


def fingerprint(y,z,e):
    return sha(np.array([*y,*z,e],dtype="<f8").tobytes())


def solve(root,pin,worker,workers):
    require(0<=worker<workers<=8 and not (root/"prediction.json").exists(),"worker")
    job,reader=verify(root,pin)
    keys=sorted(reader)
    for n,k in enumerate(keys[worker::workers]):
        y,z,e=reader[k]
        inp=fingerprint(y,z,e)
        path=root/"output"/(k+".json")
        if path.exists():
            x=check(path.read_bytes())
            require(inp==x["input_sha256"],"stale input")
            dual.verify(y,z,e,x["v"]["dual"])
            continue
        y.setflags(write=False)
        z.setflags(write=False)
        out=encode(dict(v=predict(y,z,e),input_sha256=inp))
        check(out)
        require(fingerprint(y,z,e)==inp,"mutated input")
        put(path,out)
        if n%64==0:
            print("saved",k,flush=True)
    require(source(root)==job["prediction"],"prediction drift")


def ledger(root,pin):
    job,reader=verify(root,pin)
    out=root/"output"
    require({p.name for p in out.iterdir()}=={k+".json" for k in reader},"unfinished")
    entries={}
    seen={}
    for k in sorted(reader):
        raw=(out/(k+".json")).read_bytes()
        key=check(raw)["input_sha256"]
        require(key==fingerprint(*reader[k]),"wrong mapping")
        entries[k]=sha(raw)
        require(seen.setdefault(key,entries[k])==entries[k],"inconsistent duplicate input")
    return encode(dict(schema="E018.prediction.1",job_sha256=pin,dev=job["dev"],
                       image_sha256=job["image_pin"],predictions=entries))


def offline(event,args):
    if event.startswith(("socket.connect","socket.bind","subprocess.Popen")):
        raise PermissionError(event)


if __name__=="__main__":
    sys.addaudithook(offline)
    root=Path(__file__).resolve().parents[1]
    p=ArgumentParser(allow_abbrev=False)
    p.add_argument("job_pin")
    sub=p.add_subparsers(dest="action",required=True)
    s=sub.add_parser("predict")
    s.add_argument("worker",type=int)
    s.add_argument("workers",type=int)
    sub.add_parser("seal")
    args=p.parse_args()
    if args.action=="predict":
        solve(root,args.job_pin,args.worker,args.workers)
    else:
        rec=ledger(root,args.job_pin)
        put(root/"prediction.json",rec)
        print(sha(rec))
