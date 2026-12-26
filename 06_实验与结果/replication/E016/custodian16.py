"""E016 study owner. Separate seed draw, custody, public input and disclosure."""
import argparse
import json
from pathlib import Path
import platform
import re
import secrets
import subprocess
from importlib.metadata import version

from paired_batch.public import require, sha, encode
from paired_batch import generate_batch, verify_batch, verify_inputs
from predict16 import source, put, ledger

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=ROOT/"04_月球数据"
ALG=ROOT/"05_算法代码"
FREEZE=HERE/"freeze.json"
PLAN=ROOT/"06_实验与结果/protocols/E016_实施.md"
RUNTIME=ROOT/"local/external/E016"
STEPS=["commitment.json","input.json","prediction.json"]


def predict_files():
    mapping={"code/predict16.py":HERE/"predict16.py"}
    for folder,pkg,names in (
        (ALG,"guarded_relief","__init__ solver operators check"),
        (ALG,"guarded_gs","__init__ inverse"),
        (ALG,"certified_patch","__init__ scan"),
        (ALG,"relief_update","__init__ relief_update"),
        (DATA,"paired_batch","__init__ public")):
        for x in names.split():
            mapping[f"code/{pkg}/{x}.py"]=folder/pkg/(x+".py")
    return mapping


def sources():
    files=[*predict_files().values(),PLAN,DATA/"paired_relief/__init__.py",
           DATA/"paired_relief/sensor.py",DATA/"paired_batch/custody.py",
           ALG/"guarded_relief/plan.md",ALG/"guarded_relief/tie.md",
           DATA/"paired_relief/PLAN.md",HERE/"score16.py",HERE/"custodian16.py"]
    return {p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in files}


def environment():
    return dict(python=platform.python_version(),os=platform.system(),
                **{p:version(p) for p in ("numpy","scipy","torch")})


def lock():
    return encode(dict(inputs=sources(),software=environment(),id="E016",groups=64))


def published(rev,n):
    require(n in range(4) and re.fullmatch("[a-f0-9]{40}",rev),"published milestone")
    def git(*args):
        return subprocess.check_output(["git","-C",str(ROOT),"--no-replace-objects",*args])
    branch=git("ls-remote","origin","refs/heads/main").decode().split()
    require(len(branch)==2 and branch[1]=="refs/heads/main","remote main")
    git("merge-base","--is-ancestor",rev,branch[0])
    require(lock()==FREEZE.read_bytes(),"not frozen")
    for p in (FREEZE,*[HERE/k for k in STEPS[:n]]):
        require(git("show",rev+":"+p.relative_to(ROOT).as_posix())==p.read_bytes(),"unpublished input")
    for k,h in sources().items():
        require(sha(git("show",rev+":"+k))==h,"source mismatch")


def stage(run,image_pin,dev):
    ids=verify_inputs(run/"images",image_pin,dev=dev)
    for name,src in predict_files().items():
        put(run/name,src.read_bytes())
    code=source(run)
    require(code=={name:sha(p.read_bytes()) for name,p in predict_files().items()},"prediction scope")
    msg=encode(dict(schema="E016.isolated.1",dev=dev,image_pin=image_pin,prediction=code,
                    constructed_nonempty=True))
    put(run/"job.json",msg)
    return sha(msg)


def generate(master,folder,dev,approved=False):
    private,run=folder/"vault",folder/"work"
    a,b=generate_batch(master,private,run/"images",dev=dev,approved=approved)
    verify_batch(private,run/"images",a,b,dev=dev)
    j=stage(run,b,dev)
    return dict(dev=dev,private=a,images=b,job=j,groups=4 if dev else 64)


def dev_run(folder):
    master=bytes(range(32))
    obj=generate(master,folder,True)
    require(obj["private"]=="02fa788f20865919e45397f9b3a7c7e72c38954e166ae3afd6cbbf23c59bfe1c"
            and obj["images"]=="7815e75304c1de5a892e2c574b2347f25568f63226c38f3d0d0228c2a72918a7",
            "dev material version changed")
    put(folder/"input.json",encode(obj))
    print("development job",obj["job"])


def execute(action,rev):
    if action=="freeze":
        put(FREEZE,lock())
        print("frozen",sha(lock()))
        return
    if action=="dev":
        dev_run(RUNTIME/"dev")
        return
    published(rev,("draw","prepare","commit","disclose").index(action))
    formal=RUNTIME/"formal"
    seed=formal/"draw.bin"
    if action=="draw":
        formal.mkdir(exist_ok=False,parents=True)
        with seed.open("xb") as f:
            f.write(secrets.token_bytes(32))
        put(HERE/STEPS[0],encode(dict(master_sha256=sha(seed.read_bytes()),freeze_sha256=sha(lock()),
                                    registered_at=rev,id="E016")))
        print("draw committed")
        return
    plan=json.loads((HERE/STEPS[0]).read_bytes())
    require(plan["freeze_sha256"]==sha(lock()),"frozen inputs shifted")
    if action=="prepare":
        master=seed.read_bytes()
        require(sha(master)==plan["master_sha256"],"draw changed")
        obj=generate(master,formal,False,approved=True)
        put(HERE/STEPS[1],encode(obj))
        print("formal job",obj["job"])
        return
    obj=json.loads((HERE/STEPS[1]).read_bytes())
    require(not obj["dev"] and obj["groups"]==64,"wrong input mode")
    run=formal/"work"
    evidence=ledger(run,obj["job"])
    require((run/"prediction.json").read_bytes()==evidence,"unsealed")
    if action=="commit":
        put(HERE/STEPS[2],evidence)
        print("prediction",sha(evidence))
        return
    require((HERE/STEPS[2]).read_bytes()==evidence,"unpublished seal")
    verify_batch(formal/"vault",run/"images",obj["private"],obj["images"],dev=False)
    master=seed.read_bytes()
    require(master==(formal/"vault/seed.bin").read_bytes() and
            sha(master)==plan["master_sha256"],"seed linkage")
    put(HERE/"reveal.json",encode(dict(seed_hex=master.hex(),prediction_sha256=sha(evidence),
                                      sealed_at=rev)))
    print("disclosure verified")


if __name__=="__main__":
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("action",choices=["dev","freeze","draw","prepare","commit","disclose"])
    p.add_argument("--published",default="")
    args=p.parse_args()
    execute(args.action,args.published)
