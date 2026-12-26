"""Separate certificate failures from truth-dependent existence, using the original slopes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rebuild import HERE,np,csv,json,gram,inner,material
from fractions import Fraction as F
from itertools import combinations


def run():
    with (HERE/"guard.csv").open(encoding="ascii",newline="") as f:
        rows={r["case"]:r for r in csv.DictReader(f)}
    moms={r["case"]:r for r in map(lambda s:json.loads(s,parse_float=F),
                                    (HERE/"moments.jsonl").read_text("ascii").splitlines())}
    todo={}
    count=0
    for k,r in rows.items():
        if r["why"]=="gap":
            todo[k]=r
            continue
        a=json.loads(r["slopes"],parse_float=F)[1]
        if max(a)<=0:
            count+=1
        else:
            G=moms[k]["G"][1]
            assert k=="0396" and max(a[:4])<0 and a[4]>0 and min(G[4])>=0
            top=a[4]**2/G[4][4]
            assert top<F(1,10**8)
            print("0396 upper",float(top))
    assert count==315 and len(todo)==26
    for k,g,s,p,x,b,d,keep,w0,digest in material():
        if k not in todo:
            continue
        v=todo[k]
        a=np.array(json.loads(v["slopes"]))[2]
        en=max(0.,float(v["energy"]))
        Q=gram(d)
        c=inner(Q,b)
        G=Q.reshape(5,-1)@d.reshape(5,-1).T
        G=(G+G.T)/2
        best=None
        for alpha in np.arange(.5,1.,.025):
            for n in range(6):
                for ix in combinations(range(5),n):
                    z=np.zeros(5)
                    if n:
                        ids=list(ix)
                        try:
                            z[ids]=np.linalg.solve(G[np.ix_(ids,ids)],a[ids]+1.e-11-alpha*c[ids])
                        except np.linalg.LinAlgError:
                            continue
                    if np.min(alpha*c+G@z-a)<1.e-12:
                        continue
                    proxy=alpha*b+np.einsum("i,ijk->jk",z,d)
                    q=gram(proxy)
                    norm=inner(q,proxy)
                    h=inner(q,proxy-b)
                    err=np.min(inner(d,q)-a)
                    if err>0 and norm>en and h<0:
                        best=(alpha,z.tolist(),err,norm-en,h)
                        break
                if best:
                    break
            if best:
                break
        yield dict(case=k,witness=bool(best),data=json.dumps(best,separators=(",",":")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--record"],["--check"]):
        raise SystemExit("barrier.py --record|--check")
    result=list(run())
    print("gap witnesses",sum(r["witness"] for r in result),len(result))
    assert len(result)==26
    path=HERE/"barrier.csv"
    if sys.argv[1]=="--record":
        with path.open("x",encoding="ascii",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(result)
    else:
        with path.open(encoding="ascii",newline="") as f:
            for a,b in zip(csv.DictReader(f),result,strict=True):
                assert a["case"]==b["case"] and a["witness"]==str(b["witness"])
