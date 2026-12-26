"""R111 supplements. Read the active ledger and rebuild only four fixed atoms."""
import json
from fractions import Fraction as Q
from rational import enclosure
from active import (np, waves, fixture, OUT, REV, reference_dual, nominal, stress,
                    require, A, N)


# rank cap, ell floor, B ceiling, negative trace, proposed conditional cost factor
CASES = dict(low=(360,30,7,True,Q(1,4)), anti=(749,23,7,True,Q(2,5)),
             ring=(749,20,7,True,Q(2,5)), hybrid=(999,25,7,True,Q(2,5)),
             boost=(776,34,9,False,Q(1,4)), detail=(556,30,4,False,Q(1,4)),
             east_boost=(693,30,17,False,Q(1,4)))


def verify_tail(rows):
    require(len(rows)==28 and set(row["name"] for row in rows)==set(CASES),"roster")
    for name,(r,l,b,neg,c) in CASES.items():
        block = [v for v in rows if v["name"]==name]
        require({(v["m"],v["cal"]) for v in block}==
                {(m,k) for m in (0,1) for k in (False,True)},"coverage")
        # Numerical premise check only. The implication below uses rational arithmetic.
        for row in block:
            tr = row["T"]
            ell = -max(tr) if neg else min(tr)-row["B"]/2
            require(row["r"]<=r and row["B"]<=b and ell>=l,
                    (name,row["r"],row["B"],ell))
        q = enclosure(r,l,b,neg)
        require(q<c,"rational implication")
        print(name,q,float(q),"<",c)


def pooled(v0,v1,steps=43):
    """Return [feasible, upper], without the common r/k multiplier."""
    a,b = np.broadcast_arrays(np.asarray(v0,dtype=float),np.asarray(v1,dtype=float))
    require(a.ndim==1 and np.all(a>=0) and np.all(b>=0),"endpoint variance")
    keep = np.maximum(a,b)>0
    a,b = a[keep],b[keep]
    if not len(a):
        return 0.,0.,0.,0.
    def cs(p):
        return np.sqrt(p.sum()*max((a/p).sum(),(b/p).sum()))
    weights = np.sqrt(np.maximum(a,b))
    original,one = weights.sum(),cs(weights)
    upper = min(original,one)
    lower = max(np.sqrt(a).sum(),np.sqrt(b).sum())
    lo,hi = 0.,1.
    for _ in range(steps):
        mid = (lo+hi)/2
        p = np.sqrt((1-mid)*a+mid*b)
        lower = max(lower,p.sum())
        upper = min(upper,cs(p))
        if np.sum((b-a)/p)>0:
            lo = mid
        else:
            hi = mid
    require(lower<=upper+1e-13 and upper<=one+1e-13 and one<=original+1e-13,"order")
    return original,one,upper,lower


def verify_phase(info):
    for a,b,expected in [([],[],0.),([0.,0.],[0.,0.],0.),([0.],[1.],1.),
                         ([1.,3.],[3.,1.],2*np.sqrt(2.)),([1.,0.],[1.,0.],1.)]:
        _,_,upper,lower = pooled(a,b)
        require(abs(upper-expected)<1e-12 and abs(lower-expected)<1e-12,"edge")
    ids = info["selected"]
    y = fixture()
    k,j = waves.K[ids],waves.J[ids]
    phase = (k[:,None,None]*A[None,:,None]+j[:,None,None]*A[None,None,:])*(2*np.pi/N)
    basis = np.stack((np.cos(phase),np.sin(phase)),axis=1)*np.sqrt(2.)/N
    atoms = np.einsum("kpij,ij,kpab->kab",basis,y,basis,optimize=True)
    q = reference_dual(atoms)
    v = np.stack([np.sum(L(q)**2,axis=(-2,-1)) for L in (nominal,stress)])
    for m in range(2):
        row = np.array(pooled(*v[:,m]))*info["radius"]/len(ids)
        diff = v[1,m]-v[0,m]
        mixed = np.any(diff>0) and np.any(diff<0)
        require(abs(row[2]-row[3])<1e-11,"duality gap")
        if mixed:
            require(row[0]>row[1],"Cauchy strict")
        else:
            require(abs(row[0]-row[3])<1e-11,"common endpoint")
        print("phase",m,*row)


if __name__ == "__main__":
    ledger = json.loads(OUT.read_text(encoding="utf-8"))
    require(ledger["revision"]==REV,"version")
    verify_tail(ledger["rows"])
    verify_phase(ledger["phase"])
