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
from guarded_detail.operators import metrics
from blind_linear_risk import engine,bank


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


def main():
    if len(sys.argv)!=3 or sys.argv[1] not in ("initial","second","third","active") or sys.argv[2] not in ("--record","--check"):
        raise SystemExit("development.py initial|active --check|--record")
    name=sys.argv[1]
    rows=run(getattr(bank,name.upper()))
    report(rows)
    f=io.StringIO()
    out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    raw=f.getvalue().encode("ascii")
    path=HERE/(name+".csv")
    if sys.argv[2]=="--check":
        if path.read_bytes()!=raw:
            raise ValueError("byte mismatch")
    else:
        with path.open("xb") as stream:
            stream.write(raw)


if __name__=="__main__":
    main()
