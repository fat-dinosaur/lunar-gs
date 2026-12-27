"""E030 sequenced, restartable CPU simulation. Study design in protocols/E030_实施.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
ALG=ROOT/"05_算法代码"
PUBLIC=ROOT/"06_实验与结果"/"replication"/"E030"
WORK=ROOT/"local"/"rehearsal"/"E030"
SEEDFILE=PUBLIC/"seeds.lock.json"
PREDICTIONS=PUBLIC/"predictions.lock.json"
sys.path[:0]=[str(ROOT/p) for p in ("02_高斯泼溅学习","04_月球数据","05_算法代码")]
from shape_gate import gate
from shape_gate.gate import need,digest,csv_rows,csv_bytes,json_bytes


def sources():
    files=[]
    for family,children in (("02_高斯泼溅学习",("unknown_law","law_cone")),
                            ("04_月球数据",("repeat_geometry","repeat_projection","reiner_orbit")),
                            ("05_算法代码",("shape_gate","native_profile","pit_forward"))):
        for child in children:
            folder=ROOT/family/child
            need((folder.is_dir() and list(folder.glob("*.py"))),"source folder")
            files.extend(folder.glob("*.py"))
    files.extend(ROOT/"04_月球数据"/"repeat_geometry"/f for f in
                 ("sources.json","labels.json","kernels.json","nominal.csv"))
    files.append(ROOT/"04_月球数据"/"next_orbit"/"inputs.csv")
    files.extend(ROOT/"06_实验与结果"/"protocols"/f for f in ("E030_实施.md","E030_开发.md"))
    return {f.relative_to(ROOT).as_posix():digest(read(f)) for f in sorted(files)}


def read(path):
    return path.read_bytes().replace(b"\r\n",b"\n")


def write(path,content):
    """Identical repeats allowed. Changed files and interrupted writes require inspection."""
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        need(read(path)==content,"different output: "+path.name)
        return
    with path.open("xb") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())


def version():
    from importlib.metadata import version as pkg
    return dict(python=sys.version.split()[0],**{n:pkg(n) for n in ("numpy","scipy","spiceypy")})


def head():
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT).decode().strip()
    need(Path(git("rev-parse","--show-toplevel")).resolve()==ROOT,"work tree")
    need(git("branch","--show-current")=="main" and not git("status","--porcelain"),"clean main")
    h=git("rev-parse","HEAD")
    need(h==git("rev-parse","origin/main"),"synchronize first")
    return h


def draw(folder):
    need(not SEEDFILE.exists() and not PREDICTIONS.exists(),"already committed")
    frozen=head()
    file=folder/"draw.json"
    hashes=sources()
    env=version()
    if not file.exists():
        b=json_bytes(dict(revision=frozen,seeds=[secrets.randbits(128)
                                               for _ in range(gate.CAL+gate.TEST)]))
        write(file,b)
    b=read(file)
    need(json.loads(b)["revision"]==frozen,"code changed after draw")
    write(SEEDFILE,json_bytes(dict(id="E030",revision=frozen,inputs=hashes,versions=env,
                      sha256=digest(b),calibration=gate.CAL,evaluation=gate.TEST)))
    print("seed commitment",digest(b),flush=True)


def verify_draw(folder):
    lock=json.loads(read(SEEDFILE))
    b=read(folder/"draw.json")
    need(digest(b)==lock["sha256"] and sources()==lock["inputs"],"seed or source mismatch")
    need(lock["versions"]==version(),"different environment")
    obj=json.loads(b)
    seeds=obj["seeds"]
    need(obj["revision"]==lock["revision"] and lock["calibration"]==gate.CAL and
         lock["evaluation"]==gate.TEST and len(seeds)==gate.CAL+gate.TEST and
         all(type(s) is int and 0<=s<2**128 for s in seeds),"seed ledger")
    return seeds


@lru_cache(None)
def geometry():
    from shape_gate import scene
    import native_profile
    opt=scene.optics()
    return opt,native_profile.make_geometry(opt.cameras)


def calculate(g,seed,nc,pilot):
    from shape_gate import scene,estimate
    opt,shell=geometry()
    shape,data=scene.generate(seed,pilot=pilot,flat_only=g<nc,opt=opt)
    maps=estimate.geometry(shape.w,(shape.cx,shape.cy),opt.projectors,opt.suns,opt.views,shell)
    p,t=[],[]
    for slot,(r,images) in enumerate(data):
        out=estimate.estimate(images,maps[r["turn"]])
        p.append(dict(group=g,slot=slot,image=r["image"],**out))
        t.append(dict(group=g,slot=slot,**r))
    need(len(t)==(16 if g<nc else 56) and list(t[0])==gate.TRUTH_KEYS and
         list(p[0])==gate.PRED_KEYS,"group schema")
    return csv_bytes(p),csv_bytes(t)


def files(folder,g):
    return tuple(folder/f"{stem}{g:03d}.{suffix}" for stem,suffix in
                 (("p","csv"),("t","csv"),("g","json")))


def group_job(folder,g,seed,nc,pilot,run):
    start=time.perf_counter()
    pred,truth,done=files(folder,g)
    p,t=calculate(g,seed,nc,pilot)
    write(pred,p)
    write(truth,t)
    write(done,json_bytes(dict(group=g,run=run,p=digest(p),t=digest(t),
                               seconds=round(time.perf_counter()-start,6))))
    return g


def verified(folder,g,run):
    pred,truth,done=files(folder,g)
    row=json.loads(read(done))
    p,t=read(pred),read(truth)
    need(row["run"]==run and row["group"]==g and row["seconds"]>=0 and
         row["p"]==digest(p) and row["t"]==digest(t),"checkpoint mismatch")
    return p,t,row["seconds"]


def predict(folder,seeds,nc,pilot,run,workers):
    start=time.perf_counter()
    pending=[]
    stop=folder/"PAUSE"
    for g in range(len(seeds)):
        if files(folder,g)[-1].is_file():
            verified(folder,g,run)
        else:
            pending.append(g)
    todo=iter(pending)
    complete=len(seeds)-len(pending)
    print("previously completed",complete,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        active=set()
        while True:
            while len(active)<workers and not stop.exists():
                g=next(todo,None)
                if g is None:
                    break
                active.add(pool.submit(group_job,folder,g,seeds[g],nc,pilot,run))
            if not active:
                break
            done,active=wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                g=future.result()
                verified(folder,g,run)
                complete+=1
                if complete%8==0 or complete==len(seeds):
                    print(f"{complete}/{len(seeds)} groups, {time.perf_counter()-start:.1f} s",flush=True)
    need(complete==len(seeds),"paused, resume with same run")


def combine(parts,columns):
    header=(",".join(columns)+"\n").encode("ascii")
    need(all(b.startswith(header) and b.endswith(b"\n") for b in parts),"header")
    return header+b"".join(b[len(header):] for b in parts)


def seal(folder,nc,nt,run,pilot):
    parts=[verified(folder,g,run) for g in range(nc+nt)]
    p=combine([a for a,_,_ in parts],gate.PRED_KEYS)
    t=combine([b for _,b,_ in parts],gate.TRUTH_KEYS)
    pred=csv_rows(p)
    cut,maxima=gate.calibrate(pred,nc,nt)
    m=csv_bytes([dict(group=i,**r) for i,r in enumerate(maxima)])
    costs=csv_bytes([dict(group=g,seconds=s) for g,(_,_,s) in enumerate(parts)])
    lock=dict(id="E030",pilot=pilot,run=run,predictions_sha256=digest(p),
              sidecar_sha256=digest(t),calibration_maxima_sha256=digest(m),
              cost_sha256=digest(costs),rows=len(pred),thresholds=cut)
    for name,data in (("predictions",p),("truth",t),("maxima",m),("cost",costs)):
        write(folder/(name+".csv"),data)
    return json_bytes(lock)


def disclose(folder,nc,nt,lock):
    cut=lock["thresholds"]
    groups,summary,details,_=gate.score(csv_rows(read(folder/"predictions.csv")),
                                      csv_rows(read(folder/"truth.csv")),cut,nc,nt)
    write(folder/"groups.csv",csv_bytes(groups))
    write(folder/"summary.json",json_bytes(summary))
    write(folder/"details.csv",csv_bytes(details))
    print("summary",summary["id"],summary["rows"],"formal",summary["formal_size"],
          "passed",summary["passed"],"errors",summary["errors"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",required=True,help="directory under local/rehearsal/E030")
    parser.add_argument("--workers",type=int,default=2)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--action",choices=("draw","predict","seal","score"))
    args=parser.parse_args()
    need(ROOT==Path.cwd().resolve() and 1<=args.workers<=8,"repository root and 1..8 workers")
    need(bool(re.fullmatch(r"pilot[a-zA-Z0-9_-]{1,24}",args.folder)) if args.pilot
         else args.folder=="locked","pilot or locked directory")
    folder=WORK/args.folder
    need(folder.resolve()==folder,"no linked folders")
    for var in ("MKL","OPENBLAS","OMP","BLIS","NUMEXPR"):
        os.environ[var+"_NUM_THREADS"]="1"
    if args.action=="draw":
        draw(folder)
        return
    if args.pilot:
        nc,nt,seeds=4,4,list(range(8))
        content=json_bytes(dict(pilot=True,inputs=sources(),versions=version(),seeds=seeds))
        write(folder/"pilot.json",content)
        seal_path=folder/"predictions.lock.json"
    else:
        head()
        nc,nt=gate.CAL,gate.TEST
        seeds=verify_draw(folder)
        content=read(SEEDFILE)
        seal_path=PREDICTIONS
    run=digest(content)
    if args.pilot or args.action=="predict":
        need(args.pilot or not seal_path.exists(),"already sealed")
        predict(folder,seeds,nc,args.pilot,run,args.workers)
        if not args.pilot:
            return
    locked=seal(folder,nc,nt,run,args.pilot)
    if args.pilot or args.action=="seal":
        write(seal_path,locked)
        print("sealed",digest(locked),flush=True)
        if not args.pilot:
            return
    need(read(seal_path)==locked,"unpublished or changed prediction lock")
    disclose(folder,nc,nt,json.loads(locked))
    if not args.pilot:
        write(PUBLIC/"draw.json",read(folder/"draw.json"))


if __name__=="__main__":
    main()
