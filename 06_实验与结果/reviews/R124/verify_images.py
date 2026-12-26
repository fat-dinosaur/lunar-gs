"""Check explicit truth-dependent witnesses on full grids via two independent scoring operators."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rebuild import HERE,np,csv,json,material,c
from score26 import direct,morphology
from morph_linear import power,select
from solve import dump


def read(name):
    with (HERE/name).open(encoding="ascii",newline="") as f:
        return list(csv.DictReader(f))


def single(r):
    c,G=np.asarray(r["C"]),np.asarray(r["G"])
    ids=np.flatnonzero(c.min(0)>1.e-13)
    assert r["h"]>0 and ids.size
    t=.99*np.minimum(1.,np.minimum((c[:2,ids]/np.diagonal(G,axis1=1,axis2=2)[:,ids]).min(0),
                                      r["h"]/c[2,ids]))
    gain=t*(2*c[:2,ids]-t*np.diagonal(G,axis1=1,axis2=2)[:,ids])
    j=(gain/np.asarray(r["loss"])[:,None]).min(0).argmax()
    return np.eye(5)[ids[j]]*t[j]


def run():
    r={x["case"]:x for x in map(json.loads,(HERE/"moments.jsonl").read_text("ascii").splitlines())}
    initial={x["case"]:x for x in read("witness.csv")}
    finite={(x["case"],x["target"]):x for x in read("finite.csv")}
    count=0
    for key,g,s,p,x,b,d,keep,w0,digest in material():
        m=r[key]
        assert m["sha"]==digest
        if m["action"]:
            continue
        W={"single":single(m),"safe":np.array(json.loads(initial[key]["w"]))}
        for k in ("pct","mm","joint"):
            row=finite[key,k]
            if row["status"]=="yes":
                W[k]=np.array(json.loads(row["primal"]))
        base=direct(b-x)
        a=morphology(x,b)
        A=a["truth_detail_rms_m"]
        B=a["aligned_detail_m"]
        for goal,w in W.items():
            assert w.min()>=0 and w.sum()<=1.
            z=b+np.einsum("i,ijk->jk",w,d)
            gain=base-direct(z-x)
            B1=morphology(x,z)["aligned_detail_m"]
            amp=abs(A-B)-abs(A-B1)
            assert min(*gain,B1-B,amp)>0
            if goal in ("pct","joint"):
                assert (gain>=.01*base).all()
            if goal in ("mm","joint"):
                assert min(B1-B,amp)>=.001
            if goal=="safe":
                prior=initial[key]
                np.testing.assert_allclose([*gain,B1-B,amp],[float(prior[k]) for k in
                                      ("gain_h","gain_d","dB","amp")],rtol=0,atol=2e-12)
            yield dict(case=key,goal=goal,weights=dump(w),h=gain[0],d=gain[1],
                       relative_min=(gain/base).min(),B_inc=B1-B,amp_inc=amp)
        count+=1
        if count%100==0:
            print("checked",count,flush=True)
    assert count==342


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--record"],["--check"]):
        raise SystemExit("verify_images.py --record|--check")
    rows=list(run())
    for goal in ("single","safe","pct","mm","joint"):
        a=[r for r in rows if r["goal"]==goal]
        print(goal,len(a),"min",*[min(v[k] for v in a) for k in ("h","d","relative_min","B_inc","amp_inc")])
    if sys.argv[1]=="--record":
        with (HERE/"direct.csv").open("x",encoding="ascii",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        for old,new in zip(read("direct.csv"),rows,strict=True):
            assert old["case"]==new["case"] and old["goal"]==new["goal"]
            for k in ("h","d","relative_min","B_inc","amp_inc"):
                assert abs(float(old[k])-new[k])<=2.e-12
        print("full-grid checks OK")
