"""Controller only. Create the data in a separate tree and bind every stage to bytes."""
from argparse import ArgumentParser
import json
from pathlib import Path
import platform
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ALG=ROOT/"05_算法代码"
MATH=ROOT/"02_高斯泼溅学习"
DATA=ROOT/"04_月球数据"
HOME=ROOT/"local/04_训练输出/E018"
sys.path[:0]=[str(DATA),str(ALG),str(MATH)]
import numpy as np
import scipy
from psf_batch import generate_batch, verify_batch
from psf_batch.public import require, encode, sha
from predict18 import put, source

PREDICTION={HERE/n:n for n in ("predict18.py","chord18.py")}
for top,sub,names in ((DATA,"psf_batch",("__init__","public")),
                      (MATH,"psf_motion_cone",("__init__","_kernel")),
                      (ALG,"psf_displacement",("__init__","proof")),
                      (ALG,"psf_proposals",("__init__","_models","_solve"))):
    for name in names:
        PREDICTION[top/sub/(name+".py")]=sub+"/"+name+".py"


def setup(folder,master,groups,dev):
    folder.mkdir(exist_ok=False,parents=True)
    work=folder/"work"
    work.mkdir()
    images=work/"images"
    cfg=dict(dev=dev,group_count=groups)
    p,i=generate_batch(master,folder/"custody",images,**cfg,approved=not dev)
    verify_batch(folder/"custody",images,p,i,**cfg)
    for path,rel in PREDICTION.items():
        put(work/"code"/rel,path.read_bytes())
    job=encode(dict(schema="E018.isolated.1",dev=dev,groups=groups,
                    image_pin=i,prediction=source(work)))
    put(work/"job.json",job)
    record=encode(dict(dev=dev,groups=groups,private=p,image=i,job=sha(job),
                       seed_sha256=sha(master)))
    put(folder/"input.json",record)
    return record


def frozen():
    paths=list(PREDICTION)+[DATA/"psf_batch/custody.py",DATA/"psf_pairs/PLAN.md",
           DATA/"psf_pairs/__init__.py",DATA/"psf_pairs/_truth.py",HERE/"score18.py",
           HERE/"custody18.py",HERE.parents[1]/"protocols/E018_实施.md"]
    return encode(dict(sources={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in paths},
                       environment=dict(python=platform.python_version(),numpy=np.__version__,
                                        scipy=scipy.__version__,os=platform.system())))


if __name__=="__main__":
    a=ArgumentParser(allow_abbrev=False)
    sub=a.add_subparsers(dest="task",required=True)
    s=sub.add_parser("dev")
    s.add_argument("name")
    s.add_argument("groups",type=int,choices=range(1,5))
    sub.add_parser("freeze")
    b=sub.add_parser("formal")
    b.add_argument("pin")
    args=a.parse_args()
    if args.task=="dev":
        require(args.name.isidentifier() and args.name.startswith("dev"),"invalid folder")
        print(setup(HOME/args.name,bytes(range(32)),args.groups,True).decode())
    elif args.task=="freeze":
        b=frozen()
        put(HERE/"freeze.json",b)
        print("freeze",sha(b))
    else:
        b=(HERE/"commitment.json").read_bytes()
        require(sha(b)==args.pin,"input commitment")
        c=json.loads(b)
        lock=frozen()
        require(c["freeze"]==sha(lock) and lock==(HERE/"freeze.json").read_bytes(),"lock")
        master=(HOME/"draw/seed.bin").read_bytes()
        require(len(master)==32 and sha(master)==c["seed_sha256"] and c["groups"]==64,"master")
        rec=setup(HOME/"evaluation",master,64,False)
        put(HERE/"input.json",rec)
        print(rec.decode())
