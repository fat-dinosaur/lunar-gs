"""Global finite-target tests on the original five columns. Optimizer proposes only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from solve import HERE,np,csv,json,dump
from scipy.optimize import minimize

TARGETS={"pct":(.01,0.),"mm":(0.,.001),"joint":(.01,.001)}


def problem(r,kind):
    ratio,amp=TARGETS[kind]
    A=r["A"]
    base=np.asarray(r["loss"])
    C,G=np.array(r["C"]),np.array(r["G"])
    den=np.r_[base,A*A,A*A]
    const=np.r_[-ratio*base,-A*amp,2*r["h"]-A*amp]/den
    grad=np.vstack((2*C[:2],C[2],-C[2]))/den[:,None]
    quad=G/base[:,None,None]
    def calc(x):
        slope=grad.copy()
        scores=const+grad@x
        qx=quad@x
        slope[:2]-=2*qx
        scores[:2]-=qx@x
        return scores,slope
    return calc


def search(r,kind):
    calc=problem(r,kind)
    col=np.zeros((4,1))-1
    def fun(t):
        return np.r_[calc(t[:5])[0]-t[5],1-t[:5].sum()]
    def jac(t):
        return np.vstack((np.hstack((calc(t[:5])[1],col)),np.r_[-np.ones(5),0.]))
    fit=minimize(lambda t:-t[-1],np.zeros(6),jac=lambda t:np.r_[np.zeros(5),-1.],
                 bounds=[(0.,None)]*5+[(None,None)],method="SLSQP",
                 constraints={"type":"ineq","fun":fun,"jac":jac},
                 options={"maxiter":150,"ftol":5e-14})
    x=np.maximum(0.,fit.x[:5])
    x/=max(1.,x.sum())*(1.+1.e-12)
    value,grad=calc(x)
    lam=np.maximum(0.,fit.multipliers[:4])
    if lam.sum()==0:
        lam=np.ones(4)
    lam=lam/lam.sum()
    v=lam@grad
    upper=lam@value-v@x+max(0.,v.max())
    lower=value.min()
    assert lower<=upper+1.e-10
    status="yes" if lower>1.e-10 else "no" if upper<-1.e-10 else "undecided"
    return dict(case=r["case"],target=kind,status=status,primal=dump(x),dual=dump(lam),
                lower=lower,upper=upper)


def main():
    if not __debug__ or sys.argv[1:] not in (["--record"],["--check"]):
        raise SystemExit("finite.py --record|--check")
    rows=[json.loads(s) for s in (HERE/"moments.jsonl").read_text("ascii").splitlines()]
    tests=[search(r,k) for r in rows if not r["action"] for k in TARGETS]
    for kind in TARGETS:
        a=[x for x in tests if x["target"]==kind]
        print(kind,len(a),*(sum(r["status"]==k for r in a) for k in ("yes","no","undecided")),
              "min decisive margin",min(max(r["lower"],-r["upper"]) for r in a))
    path=HERE/"finite.csv"
    if sys.argv[1]=="--record":
        with path.open("x",encoding="ascii",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(tests[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(tests)
    else:
        with path.open(encoding="ascii",newline="") as f:
            for old,new in zip(csv.DictReader(f),tests,strict=True):
                assert all(old[k]==new[k] for k in ("target","case","status"))
        print("classification reproduced")


if __name__=="__main__":
    main()
