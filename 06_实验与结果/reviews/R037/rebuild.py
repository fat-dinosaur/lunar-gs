"""Read only pinned public Git objects. Each run lives below this worktree's ignored local/."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
from pathlib import Path
from hashlib import sha256
import json
import subprocess as sp
import sys
from time import sleep

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
REP = "06_实验与结果/replication/E011"
REC = "06_实验与结果/records/E011"
REV = "9ec27585de8f9849b3aa02c8c9523dd1c5bf60a5"
SEALED = "4b7d6e0c3d2f5dca4ab61424e31a65182ef4515c"
BASE = TREE/"local"/"R037_reproduction"
COPY = BASE/"source"
WORK = BASE/"worlds"
PUBLIC = WORK/"public"
PKG = WORK/"package"
SEED = BASE/"released.hex"
if not __debug__:
    raise RuntimeError("assertions required")


def git(*args):
    return sp.check_output(["git","--no-replace-objects",*args], cwd=TREE)


def blob(file,rev=REV):
    return git("show",rev+":"+file)


def sha(b):
    return sha256(b).hexdigest()


def write(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("xb") as f:
        f.write(b)


def emit(file,obj):
    raw = (json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,default=str)+"\n").encode()
    if (HERE/file).exists():
        assert raw == (HERE/file).read_bytes(),file
    else:
        write(HERE/file,raw)


def lock():
    git("merge-base","--is-ancestor",SEALED,REV)
    freeze = blob(REP+"/freeze.json")
    assert freeze == blob(REP+"/freeze.json",SEALED)
    code = json.loads(freeze)
    selected = [REP+"/"+f for f in ("freeze.json","commitment.json","input.json","prediction.json")]
    for name in code:
        assert name.startswith(("05_算法代码/guarded_gs/","05_算法代码/certified_patch/",
                                "05_算法代码/relief_update/",REP+"/","06_实验与结果/protocols/E011_"))
        assert ".." not in name and "\\" not in name
    for name in [*code,*selected]:
        raw = blob(name)
        assert raw == blob(name,SEALED)
        if name in code:
            assert sha(raw.replace(b"\r\n",b"\n"))==code[name], name
        yield name,raw


def roots():
    return tuple(sha(blob(REP+"/"+name+".json",SEALED)) for name in ("input","prediction"))


def call(module,*args):
    return [sys.executable,"-B","-u",str(COPY/REP/(module+"11.py")),*map(str,args)]


def stage():
    assert BASE.resolve().is_relative_to(TREE.resolve()) and not WORK.exists() and not COPY.exists()
    for path,raw in lock():
        write(COPY/path,raw)
    write(SEED,blob(REC+"/seed.hex"))
    seed = bytes.fromhex(SEED.read_text("ascii"))
    assert len(seed)==32
    commitment = json.loads((COPY/REP/"commitment.json").read_bytes())
    assert sha(seed)==commitment["seed_commitment"] and sha((COPY/REP/"freeze.json").read_bytes())==commitment["code"]
    sp.run(call("generate","rebuild",WORK,"--seed-hex",SEED),cwd=COPY,check=True)
    assert (PUBLIC/"input.json").read_bytes()==(COPY/REP/"input.json").read_bytes()


def predict():
    h,s = roots()
    assert sha((PUBLIC/"input.json").read_bytes())==h and not PKG.exists()
    logs = [(BASE/f"worker{i}.txt").open("xb") for i in range(2)]
    try:
        ps = [sp.Popen(call("predict","predict",h,PUBLIC,PKG,"--worker",i,2),
                       cwd=COPY,stdout=logs[i],stderr=sp.STDOUT) for i in range(2)]
        while any(p.poll() is None for p in ps):
            sleep(10)
            print("outputs",len(list((PKG/"outputs").glob("*.bin"))),flush=True)
        assert [p.wait() for p in ps]==[0,0]
    finally:
        for log in logs:
            log.close()
    sp.run(call("predict","seal",h,PUBLIC,PKG),cwd=COPY,check=True)
    assert (PKG/"prediction.json").read_bytes()==(COPY/REP/"prediction.json").read_bytes()
    print("reproduced",h,s,flush=True)


if __name__=="__main__":
    assert sys.argv[1:]==[]
    stage()
    predict()
