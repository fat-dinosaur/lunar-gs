"""E032: apply the unchanged A screen to five preset query positions. No fit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import time

for name in ("MKL","OPENBLAS","OMP","BLIS","NUMEXPR"):
    os.environ[name+"_NUM_THREADS"]="1"

import numpy as np
from fetch32 import CACHE,ROOT,WINDOWS,PIDS,plan,require,validate,verified,getblock,save,encode
from primary_screen import panel,grid
from primary_screen.screen import THRESHOLD,CONTRAST,_runs
from primary_reader.spec import SPECIAL,VALID_MIN

SHIFTS=(((0.,0.),(0.,0.)),((0.,0.),(2.,0.)),((0.,0.),(-2.,0.)),
        ((0.,0.),(0.,2.)),((0.,0.),(0.,-2.)))
LABELS=("base","east","west","north","south")
FIELDS=("h","score","corr","contrast","upper","max_contrast","flags","possible","peaks","high")


@lru_cache(None)
def inputs():
    cameras,boxes=plan()
    require(encode(validate(boxes))==(CACHE/"receipt.json").read_bytes(),"unverified sources")
    return cameras,boxes,{pid:verified(pid,boxes) for pid in PIDS}


def quality(block):
    y=block.signal
    raw=block.raw
    w=block.window
    require(block.interior.all() and np.array_equal(block.valid,raw>=VALID_MIN),"interior")
    def diff(axis):
        d=np.diff(y,axis=axis)
        d=d[np.isfinite(d)]
        return None if not len(d) else [float(x) for x in np.quantile(abs(d),[.5,.9,.99])]
    x=y[block.valid]
    return {"bounds":[w.line0,w.line1,w.sample0,w.sample1],
            "sha256":block.packed_sha256,"size":raw.size,"valid":len(x),
            "nonpositive":int((x<=0.).sum()),"unknown_reserved":int(((raw<VALID_MIN)&
                      (raw>max(SPECIAL))).sum()),
            "special":{name:int((raw==value).sum()) for value,name in SPECIAL.items()},
            "quantiles":None if not len(x) else np.quantile(x,[0,.01,.1,.5,.9,.99,1.]).tolist(),
            "abs_horizontal":diff(1),"abs_vertical":diff(0)}


def signature(s):
    # Same quantization and field order as primary_screen.verify.fingerprint.
    h=sha256()
    for key in FIELDS[:-2]:
        a=getattr(s,key)
        q=np.nan_to_num(a.astype(float),nan=-10.,posinf=10.,neginf=-11.)
        h.update(np.rint(q*1e9).astype("<i8").tobytes())
    for key in FIELDS[-2:]:
        h.update(np.asarray(getattr(s,key),dtype="<i8").tobytes())
    return h.hexdigest()


def pack(s):
    ok=np.isfinite(s.score)
    i=int(np.nanargmax(s.score)) if ok.any() else None
    require(np.array_equal(s.h,grid(s.k)) and THRESHOLD==.96 and CONTRAST==.003,
            "unregistered changes")
    return dict(k=s.k,shifts=s.shifts,n=len(ok),valid_score=int(ok.sum()),
                unknown=int(s.flags.any(axis=1).sum()),peaks=len(s.peaks),
                high=[list(p) for p in s.high],unknown_runs=_runs(s.flags.any(axis=1)),
                possible_runs=_runs(s.possible),possible=int(s.possible.sum()),
                spans=s.spans,status=s.status,reasons=s.reasons,first_max_index=i,
                max_score=float(s.score[i]) if i is not None else None,
                first_max_m=float(s.h[i]) if i is not None else None,
                sha256_1e9=signature(s))


def one(task):
    out,k=task
    start=time.perf_counter()
    target=out/f"k{k+7:02d}.json"
    require(not target.exists(),"choose a fresh directory")
    cameras,boxes,sources=inputs()
    blocks={p:getblock(p,boxes[k][p],sources[p]) for p in PIDS}
    qa={p:quality(blocks[p]) for p in PIDS}
    report=panel(k,cameras,blocks,SHIFTS)
    curves={}
    for kname,s in zip(LABELS,report.scans,strict=True):
        curves[kname]=pack(s)
        payload={key:(np.asarray(getattr(s,key),dtype="<i8").reshape(-1,2)
                      if key in FIELDS[-2:] else getattr(s,key)) for key in FIELDS}
        buf=io.BytesIO()
        np.savez(buf,**payload)
        save(out/f"k{k+7:02d}_{kname}.npz",buf.getvalue())
    entry=dict(k=k,quality=qa,curves=curves,status=report.status,reasons=report.reasons)
    save(target,(json.dumps(entry,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode())
    print("screened k",k,"seconds",round(time.perf_counter()-start,2),flush=True)
    return k


def main(args):
    require(ROOT==Path.cwd().resolve() and re.fullmatch(r"screen[a-zA-Z0-9_-]{1,24}",args.folder),
            "run from root, new screen directory")
    folder=CACHE/args.folder
    require(folder.resolve()==folder,"linked work folder")
    folder.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        ok=list(pool.map(one,[(folder,k) for k in WINDOWS]))
    require(ok==list(WINDOWS),"partial")
    items=[json.loads((folder/f"k{k+7:02d}.json").read_bytes()) for k in ok]
    require(sum(r["n"] for item in items for r in item["curves"].values())==944065,"not full domain")
    print("15 windows complete. Nominal clusters",sum(t["curves"]["base"]["status"]!="reject"
          for t in items),"compatible",sum(t["status"]!="reject" for t in items),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",required=True)
    parser.add_argument("--workers",type=int,choices=(1,2,3),default=2)
    main(parser.parse_args())
