"""Fixed E025 development groups only. Never imported by the predictor."""
import os
for key in ("OMP_NUM_THREADS","OMP_THREAD_LIMIT","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

from pathlib import Path
import csv
import io
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"04_月球数据"),str(ROOT/"05_算法代码")]

import numpy as np
import relief_fission as rf
from guarded_detail.operators import metrics,remove,read,E,S
from blind_linear_risk import engine,bank,waves,predict


def region(error,total):
    """Split the existing detrended squared errors by site or edge midpoint."""
    r=np.hypot(E,S)
    z=remove(error)
    v,h=read(z)
    def gain(a):
        return a[0]**2-a[1]**2
    height=gain(z).ravel()
    disc=np.r_[gain(v).ravel(),gain(h).ravel()]
    middle=np.r_[r[3:-3,1:-1].ravel(),r[1:-1,3:-3].ravel()]
    core=(r.ravel()<=24.,middle<=24.)
    out={}
    for i,a in enumerate((height,disc)):
        mask=core[i]
        out[f"core{i}"]=a[mask].mean()
        out[f"outer{i}"]=a[~mask].mean()
        check=(out[f"core{i}"]*mask.sum()+out[f"outer{i}"]*(~mask).sum())/len(a)
        np.testing.assert_allclose(check,total[i],atol=2e-14,rtol=1e-12)
    return out


def row(g,scene,mode,names,data):
    y=scene["y"]
    out,ds=engine.apply(y,names,data,mode)
    v=scene["x"]
    loss=metrics(np.stack((out["plane"]-v,out["update"]-v)))
    delta=loss[0]-loss[1]
    actual=np.sum((engine.dual(data[1])*(y-v)),axis=(-1,-2))
    bad=np.max(actual-np.array(ds["upper"])[:,:len(names)])
    record=dict(group=g,family=scene["family"],regime=scene["regime"],mode=mode,
                lo=ds["interval"][0],hi=ds["interval"][1],
                base0=loss[0,0],base1=loss[0,1],gain0=delta[0],gain1=delta[1],
                lb0=ds["lb"][0],lb1=ds["lb"][1],step=int(ds["moved"]),
                win=int(delta.min()>1e-8),harm=int(delta.min()<-1e-8),
                overshoot=float(np.max(ds["lb"]-delta)),max_error_minus_upper=float(bad),
                weights=json.dumps(dict(zip(ds["names"],ds["weights"],strict=True)),separators=(",",":")),
                slopes=json.dumps(ds["slopes"],separators=(",",":")))
    if "waves" in ds["names"]:
        record["waves"]=','.join(map(str,ds["waves"]))
    if names==bank.ACTIVE:
        test,note=predict(y,noise=mode)
        for key in out:
            np.testing.assert_array_equal(test[key],out[key])
        assert json.dumps(ds,allow_nan=False)==json.dumps(note,allow_nan=False)
        record.update(region(np.stack((out["plane"]-v,out["update"]-v)),delta))
        z,upper=waves.limits(y,*ds["interval"],ds["wave_delta"])
        true_wave=np.einsum("jv,mjv->mj",z,waves.coefficients(engine.dual(y-v)))
        record["max_wave_error_minus_upper"]=np.max(true_wave-upper)
        t=int(scene["regime"]=="stress")
        record["model_hit"]=int(ds["interval"][0]<=t<=ds["interval"][1])
    return record


def run(names):
    rows=[]
    for group in range(4):
        scenes=rf.generate(bytes(range(32)),group)
        assert len(scenes)==8
        for scene in scenes:
            data=engine.terms(scene["y"],names)
            for mode in engine.MODES:
                rows.append(row(group,scene,mode,names,data))
    return rows


def report(rows):
    for regime in ("nominal","stress"):
        for mode in engine.MODES:
            a=[r for r in rows if r["regime"]==regime and r["mode"]==mode]
            assert len(a)==16
            print(regime,mode," ".join(f"{k}={sum(x[k] for x in a)}" for k in ("step","win","harm")),
                  "overshoots",sum(x["overshoot"]>1e-8 for x in a),
                  "miss",sum(x["max_error_minus_upper"]>1e-8 for x in a),
                  "".join("+" if x["win"] else "-" if x["harm"] else "." for x in a),
                  "mean_gain",*[round(np.mean([x[k] for x in a]),6) for k in ("gain0","gain1")])


def compare(path,raw,strict):
    want=path.read_bytes()
    if want==raw:
        print(path.name,"byte match")
        return
    ref=csv.DictReader(io.StringIO(want.decode("ascii")))
    got=csv.DictReader(io.StringIO(raw.decode("ascii")))
    assert ref.fieldnames==got.fieldnames
    exact=("group","family","regime","mode","lo","hi","step","win","harm","waves","model_hit")
    worst={}
    seen=0
    for i,(a,b) in enumerate(zip(ref,got,strict=True)):
        seen+=int(a!=b)
        for key in a:
            if a[key]==b[key]:
                continue
            if key in exact:
                raise ValueError((i,key,a[key],b[key]))
            if key=="weights":
                u,v=json.loads(a[key]),json.loads(b[key])
                assert list(u)==list(v)
                x,y=np.array(list(u.values())),np.array(list(v.values()))
                np.testing.assert_array_equal(x>0,y>0)
            elif key=="slopes":
                x,y=np.array(json.loads(a[key])),np.array(json.loads(b[key]))
            else:
                x,y=np.array(float(a[key])),np.array(float(b[key]))
            assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
            err=float(np.max(abs(x-y)))
            worst[key]=max(worst.get(key,0.),err)
            if err>1.e-12:
                raise ValueError((i,key,err))
    print(path.name,seen,"nonidentical rows, max abs differences",worst)
    if strict:
        raise ValueError("byte mismatch")


def main():
    if not __debug__:
        raise RuntimeError("run with checks enabled")
    if len(sys.argv)!=3 or sys.argv[1] not in ("initial","second","third","active") or sys.argv[2] not in ("--record","--check","--numerical"):
        raise SystemExit("development.py initial|second|third|active --check|--numerical|--record")
    name=sys.argv[1]
    rows=run(getattr(bank,name.upper()))
    report(rows)
    f=io.StringIO()
    out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    raw=f.getvalue().encode("ascii")
    path=HERE/(name+".csv")
    if sys.argv[2]!="--record":
        compare(path,raw,sys.argv[2]=="--check")
    else:
        with path.open("xb") as stream:
            stream.write(raw)


if __name__=="__main__":
    main()
