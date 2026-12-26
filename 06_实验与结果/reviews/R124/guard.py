"""Is the E027 two-risk lower bound blocked even with continuous weights?"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rebuild import material,c,np,HERE,csv
from solve import vertices,dump
from morph_linear import select,power
from collections import Counter


def evaluate():
    # material() handles the hash checks, pre-application direction and phase comparisons.
    for key,g,s,p,x,b,d,keep,w0,digest,y in material(with_y=True):
        if int(s["action"]):
            continue
        bp,dp,a,meta=c.calibrated(y,"calibrated",c.ACTIVE)
        np.testing.assert_array_equal(bp,b)
        np.testing.assert_array_equal(dp,d)
        meta["energy_raw"]-=power.CORRECTION
        _,info=select(b,d,a,meta,"strict")
        assert not info["moved"] and info["why"]==s["why"]
        # Either a positive ray of the two slopes, or a strict separator.
        q=a[:2]
        scale=np.maximum(abs(q).max(axis=1),1.e-20)
        P=vertices(q/scale[:,None])
        dual=vertices(-q.T/scale)/scale
        dual/=dual.sum(axis=1,keepdims=True)
        i=(P@q.T).min(axis=1).argmax()
        j=(dual@q).max(axis=1).argmin()
        low=float(np.min(q@P[i]))
        hi=float(np.max(dual[j]@q))
        assert low<=hi+1.e-12
        tag="positive" if low>1.e-13 else "blocked" if hi<-1.e-13 else "uncertain"
        yield dict(case=key,family=s["family"],regime=s["regime"],why=s["why"],
                   cone=tag,lower=low,upper=hi,height_max=q[0].max(),disc_max=q[1].max(),
                   slopes=dump(a),ray=dump(P[i]),separator=dump(dual[j]),
                   energy=meta["energy_raw"],gap=info["max_gap"])


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--record"],["--check"]):
        raise SystemExit("guard.py --record|--check")
    rows=list(evaluate())
    assert len(rows)==342
    print(Counter((r["why"],r["cone"]) for r in rows))
    print(Counter((r["family"],r["why"]) for r in rows))
    print(Counter((r["height_max"]>0,r["disc_max"]>0) for r in rows if r["why"]=="risk"))
    path=HERE/"guard.csv"
    if sys.argv[1]=="--record":
        with path.open("x",encoding="ascii",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        with path.open(encoding="ascii",newline="") as f:
            for old,new in zip(csv.DictReader(f),rows,strict=True):
                assert all(old[k]==new[k] for k in ("case","family","regime","why","cone"))
                for k in ("lower","upper","height_max","disc_max","energy","gap"):
                    if new[k] is not None:
                        assert abs(float(old[k])-new[k])<1.e-12
        print("guard check OK")
