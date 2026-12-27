"""Knot times only. No attempt to infer a jitter waveform from pointing samples."""
import argparse
import hashlib
import json
import sys
import numpy as np
from geometry import HERE, POOL, CK, BUS, prepare, check


def count(sp, filename, frame, left, right):
    handle = sp.dafopr(str(POOL/filename))
    start,end = (sp.sce2c(-85,t) for t in (left,right))
    result = []
    try:
        sp.dafbfs(handle)
        while sp.daffna():
            desc = sp.dafgs(5)
            (lo,hi), ints = sp.dafus(desc,2,6)
            if ints[0]!=frame or hi<start or lo>end:
                continue
            check(ints[2]==3 and lo<=start and end<=hi,"unexpected segment")
            n = sp.cknr03(handle,desc)

            def tag(i):
                return float(sp.ckgr03(handle,desc,i)[0])

            first,last = 1,n
            while first<last:
                j=(first+last)//2
                if tag(j)<start:
                    first=j+1
                else:
                    last=j
            check(first>1 and tag(first-1)<start<=tag(first),"left bracket")
            i = first-1
            times = [sp.sct2e(-85,tag(i))]
            while times[-1]<right:
                i+=1
                check(i<=n,"right bracket")
                times.append(sp.sct2e(-85,tag(i)))
            times = np.asarray(times)
            dt = np.diff(times)
            check(dt.min()>0,"clock")
            inside = (times>=left)&(times<=right)
            result.append(dict(id=frame,type=int(ints[2]),knots_inside=int(inside.sum()),
                               bracket_interval_ms=[1000*x(dt) for x in (min,np.median,max)],
                               relative_s=(times-left).tolist()))
    finally:
        sp.dafcls(handle)
    check(len(result)==1,"multiple segments")
    return result[0]


def run(sp):
    check(sp.ktotal("ALL")==0,"fresh pool")
    try:
        cams,_ = prepare(sp)
        base = (HERE/"geometry.json").read_bytes()
        check(hashlib.sha256(base).hexdigest()=="a5e49e75ddb596d3309286a9ecc32a02125abbda02b9d96912ec0c5c92dda41f","geometry")
        rows = json.loads(base)["centers_0m"]
        result = {}
        for j,c in enumerate(cams,1):
            lo,hi = (c.et(r["v"+str(j)]) for r in (rows[0],rows[-1]))
            result[c.pid]=dict(span_s=hi-lo,bus=count(sp,BUS,-85000,lo,hi),
                               nac=count(sp,CK,-85610,lo,hi))
        return result
    finally:
        sp.kclear()


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--record",action="store_true")
    args=arg.parse_args()
    try:
        import spiceypy as sp
    except ModuleNotFoundError:
        sys.path.append("local/pkg/Lib/site-packages")
        import spiceypy as sp
        sys.path.pop()
    result = run(sp)
    for pid,r in result.items():
        for k in ("bus","nac"):
            print(pid,k,r[k]["knots_inside"],r[k]["bracket_interval_ms"])
    data=(json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    path=HERE/"cadence.json"
    if args.record and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    check(data==path.read_bytes(),"cadence mismatch")
    print("PASS",hashlib.sha256(data).hexdigest())
