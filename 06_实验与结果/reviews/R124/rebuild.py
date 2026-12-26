"""R124: in-memory reconstruction from the disclosed E027 master only."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","OMP_THREAD_LIMIT","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
os.environ["MKL_CBWR"]="AVX2"
os.environ["MKL_DYNAMIC"]="FALSE"
import sys
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PUB=ROOT/"06_实验与结果/replication"
P=PUB/"E027"
sys.path[:0]=[str(PUB/"E026"),str(ROOT/"05_算法代码"),str(ROOT/"04_月球数据")]
from custody26 import inputs
import numpy as np
from morph_linear import contrasts as c
from guarded_detail.operators import metrics
from morph_linear.local_metric import gram,inner


def table(kind,method):
    with (P/"tables"/(kind+"_01.csv")).open(encoding="utf-8-sig",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["method"]==method]
    assert len(rows)==len({r["case"] for r in rows})==768
    return {r["case"]:r for r in rows}


def material(with_y=False):
    master=bytes.fromhex(json.loads((P/"reveal.json").read_bytes())["master"])
    data=inputs(master,False)
    hashes=json.loads((P/"input.json").read_bytes())["files"]
    assert len(data)==768 and hashes=={key:hashlib.sha256(v[3]).hexdigest() for key,v in data.items()}
    print("768 input SHA-256 matched",flush=True)
    plane=table("scenes","plane")
    strict=table("scenes","strict")
    w=table("weights","strict")
    for key,(digest,g,scene,raw) in data.items():
        p,s,z=plane[key],strict[key],w[key]
        if scene["family"]=="smooth" or scene["regime"]=="nominal":
            continue
        for row in (p,s):
            assert (int(row["group"]),row["regime"],row["family"])==(g,scene["regime"],scene["family"])
        y=np.frombuffer(raw,dtype="<f8").reshape(2,65,65)[0]
        assert np.array_equal(y,scene["y"])
        b=c.base(y)
        core=c.build(y,c.ACTIVE)
        lo,hi=c.interval(y)
        extra,_,keep=c.phases(y,b,lo,hi)
        assert (lo,hi)==(float(s["lo"]),float(s["hi"]))
        assert z["names"].split("|")==[*c.ACTIVE,"waves"] and "|".join(map(str,keep))==z["waves"]
        d=np.concatenate((core,extra[None]))
        w0=np.array([float(z["w"+str(j)]) for j in range(5)])
        assert int(s["action"])==int(w0.any())
        x=scene["x"]
        item=(key,g,s,p,x,b,d,keep,w0,digest)
        yield (*item,y) if with_y else item


def run():
    result=[]
    for key,g,s,p,x,b,d,keep,w,digest in material():
        q=c.triple(d)
        grad=inner(q,x)
        grad[:2]-=inner(q[:2],b)
        G=q[:2].reshape(2,5,-1)@d.reshape(5,-1).T
        G=(G+G.transpose(0,2,1))/2
        a=float(np.sqrt(inner(x,gram(x))))
        base=float(inner(gram(x),b)/a)
        h=float(inner(gram(x),x-b))
        loss=metrics(b-x)
        np.testing.assert_allclose([*loss,a,base],[float(p[k]) for k in ("h","d","a","b")],
                                   atol=2.e-12,rtol=1.e-11)
        assert a>1.e-8 and abs(h-a*(a-base))<1.e-12
        gain=2*grad[:2]@w-w@G@w
        B=base+float(grad[2]@w)/a
        np.testing.assert_allclose([*gain,B],[float(s[k]) for k in ("gain_h","gain_d","b")],
                                   atol=2.e-12,rtol=1.e-11)
        result.append(dict(case=key,sha=digest,group=g,family=s["family"],regime=s["regime"],
                           why=s["why"],action=int(s["action"]),waves=keep,A=a,B=base,h=h,
                           loss=loss.tolist(),C=grad.tolist(),G=G.tolist()))
        if len(result)%96==0:
            print("checked",len(result),flush=True)
    assert len(result)==384 and sum(r["action"] for r in result)==42
    return result


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--record"],["--check"]):
        raise SystemExit("rebuild.py --record|--check")
    rows=run()
    path=HERE/"moments.jsonl"
    if sys.argv[1]=="--record":
        with path.open("x",encoding="ascii",newline="") as f:
            for r in rows:
                print(json.dumps(r,separators=(",",":"),allow_nan=False),file=f)
    else:
        for r,line in zip(rows,path.read_text(encoding="ascii").splitlines(),strict=True):
            ref=json.loads(line)
            for k in r:
                if k in ("loss","C","G","A","B","h"):
                    np.testing.assert_allclose(r[k],ref[k],atol=1.e-12,rtol=0)
                else:
                    assert r[k]==ref[k]
        print("matched moments")
