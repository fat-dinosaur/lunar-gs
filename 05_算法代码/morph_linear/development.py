"""Four public E025 development groups, known endpoints and same-grid screening."""
import os
for key in ("OMP_NUM_THREADS","OMP_THREAD_LIMIT","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import csv
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"04_月球数据"),str(ROOT/"05_算法代码"),str(ROOT/"06_实验与结果/reviews/R105")]
import numpy as np
import relief_fission as rf
import blind_linear_risk as ref
from guarded_detail.operators import metrics
from morph_linear import select,calibrated,gram,inner,predict
from morph_linear import contrasts
from shape import summarise


def detail(x,z):
    m=summarise(x,z)
    return np.array([m[k] for k in ("truth_detail_rms_m","aligned_detail_m",
                                    "unmatched_rms_m","detail_rmse_m")])


def score(g,case,mode,method,out,info):
    x=case["x"]
    b,z=out["plane"],out["update"]
    d=z-b
    a,v,c,r=detail(x,b)
    a2,u,c2,r2=detail(x,z)
    assert a==a2
    gain=np.diff(metrics(np.stack((z-x,b-x))),axis=0)[0]
    jump=inner(gram(x),d)
    gap=inner(gram(x),x-b-.5*d)
    np.testing.assert_allclose([inner(gram(x),x),jump,gap],
                               [a*a,a*(u-v),a*(a-.5*(u+v))],atol=1e-12,rtol=1e-10)
    return dict(group=g,family=case["family"],regime=case["regime"],mode=mode,method=method,
                step=int(info["moved"]),why=info.get("why",""),gain0=gain[0],gain1=gain[1],
                lb0=info["lb"][0],lb1=info["lb"][1],A=a,B_base=v,B=u,B_gain=u-v,
                amp_gain=abs(v-a)-abs(u-a),C_base=c,C=c2,R_base=r,R=r2,jump=jump,gap=gap,
                jump_lb=info.get("alignment_lb"),gap_lb=info.get("gap_lb"),
                best_risk=info.get("max_risk"),best_alignment=info.get("max_alignment"),
                best_jump=info.get("max_jump"),best_gap=info.get("max_gap"),
                weights=json.dumps(dict(zip(info["names"],info["weights"],strict=True)),separators=(",",":")),
                waves=",".join(map(str,info["waves"])),slopes=json.dumps(info["slopes"],separators=(",",":")))


def run(names,release=False):
    rows=[]
    for g in range(4):
        scenes=rf.generate(bytes(range(32)),g)
        assert len(scenes)==8
        for scene in scenes:
            y=scene["y"]
            for mode in ("known","calibrated"):
                noise=scene["regime"] if mode=="known" else mode
                baseline=ref.predict(y,noise=noise)
                if not release:
                    data=calibrated(y,noise,names)
                actions={"E026":baseline}
                for goal in ("signed","strict"):
                    actions[goal]=(predict(y,noise=noise,goal=goal) if release else select(*data,goal))
                    assert np.array_equal(actions[goal][0]["plane"],baseline[0]["plane"])
                    json.dumps(actions[goal][1],allow_nan=False)
                for key,pair in actions.items():
                    row=score(g,scene,mode,key,*pair)
                    if names==contrasts.ACTIVE:
                        info=pair[1]
                        row.update(lo=info["interval"][0],hi=info["interval"][1],
                                   energy_raw=info.get("energy_raw"))
                    if release:
                        for field in ("A_upper_m","B_gain_lb_m","amp_gain_lb_m"):
                            row[field]=info.get(field)
                    rows.append(row)
        print("group",g,"done",flush=True)
    return rows


def report(rows):
    for m in ("known","calibrated"):
        for reg in ("nominal","stress"):
            for name in ("E026","signed","strict"):
                r=[x for x in rows if (x["mode"],x["regime"],x["method"])==(m,reg,name)]
                assert len(r)==16
                patterns=["".join("+" if x[k]>1e-9 else "-" if x[k]<-1e-9 else "." for x in r)
                          for k in ("B_gain","amp_gain")]
                print(m,reg,name,sum(x["step"] for x in r),*patterns,"avg",
                      *["%.7f"%np.mean([x[k] for x in r]) for k in ("gain0","gain1","B_gain","amp_gain")])


def main():
    if not __debug__ or len(sys.argv)!=3 or sys.argv[1] not in ("first","second","third","active","release") or sys.argv[2] not in ("--record","--check"):
        raise SystemExit("development.py first|second|third|active|release --record|--check")
    name=sys.argv[1]
    rows=run(contrasts.ACTIVE,True) if name=="release" else run(getattr(contrasts,name.upper()))
    report(rows)
    target=HERE/(name+".csv")
    if sys.argv[2]=="--record":
        with target.open("x",encoding="ascii",newline="") as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    else:
        with target.open(encoding="ascii",newline="") as f:
            for a,b in zip(csv.DictReader(f),rows,strict=True):
                assert list(a)==list(b)
                for k in a:
                    if k in ("weights","slopes"):
                        v,w=json.loads(a[k]),json.loads(b[k])
                        if k=="weights":
                            assert list(v)==list(w)
                            v,w=list(v.values()),list(w.values())
                            assert (np.sign(v)==np.sign(w)).all()
                        np.testing.assert_allclose(v,w,atol=1.e-12,rtol=0.)
                    elif isinstance(b[k],(float,np.floating)):
                        assert abs(float(a[k])-b[k])<=1.e-12
                    else:
                        assert a[k]==("" if b[k] is None else str(b[k]))
        print("numeric match")


if __name__=="__main__":
    main()
