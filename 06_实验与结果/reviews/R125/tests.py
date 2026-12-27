"""Boundary, transcription, and exact local-metric checks. Algebra fixtures only."""
from fractions import Fraction as F
import sys
from pathlib import Path
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","OMP_THREAD_LIMIT","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/"R105")]
import numpy as np
from shape import _detail
import metric
import proof


def one_entry(p,q):
    # Independent 2-D rational weighted least-squares calculation on windows
    # containing both impulses. No separability formula or matrix square root.
    def starts(i,j):
        return range(max(i-4,j-4,0),min(i,j,60)+1)
    def share(i,j):
        return F(1,len(starts(i,i))*len(starts(j,j)))
    result=F(0)
    for r in starts(p[0],q[0]):
        for c in starts(p[1],q[1]):
            cells=[(i,j,share(i,j)) for i in range(r,r+5) for j in range(c,c+5)]
            s=sum(w for _,_,w in cells)
            u=sum(w*i for i,j,w in cells)/s
            v=sum(w*j for i,j,w in cells)/s
            rr=sum(w*(i-u)**2 for i,j,w in cells)
            cc=sum(w*(j-v)**2 for i,j,w in cells)
            assert sum(w*(i-u)*(j-v) for i,j,w in cells)==0
            proj=1/s+(p[0]-u)*(q[0]-u)/rr+(p[1]-v)*(q[1]-v)/cc
            result+=(p==q)*share(*p)-share(*p)*share(*q)*proj
    return result/(65*65)


def boundaries():
    points=[(0,0),(0,2),(1,4),(4,4),(32,32),(34,31),(60,62),(63,64),(64,64)]
    a=np.zeros((len(points)+2,65,65))
    for i,p in enumerate(points):
        a[(i,*p)]=1.
    x,y=np.indices((65,65))
    a[-2]=2.+x-3.*y
    a[-1]=1.+np.ldexp(a[4],-52)
    g=metric.exact(a)
    den=g["denominator"]
    for i,p in enumerate(points):
        for j,q in enumerate(points):
            assert F(g["entries"][i][j],den)==one_entry(p,q)
    assert not any(g["entries"][-2])
    assert F(g["entries"][-1][-1],den)==F(22,25*4225*2**104)
    assert _detail(a[-1])[0] is None
    print("81 exact impulse products, affine kernel and relative zero-cutoff example OK")


def counterexamples():
    # One-dimensional example embedded in five identical columns.
    G=[[F(1)]*6 for _ in range(6)]
    v=[F(3,4)]+[F(0)]*5
    ell=[F(1,2)]*5
    L=F(1,4)
    check=proof.test(G,ell,L,v)
    assert check["strong"] and check["delta"]==F(3,16)
    # w=e_1, b=1, x=2, Q0=Q1=W=1. Actual errors decrease, despite the barrier.
    assert (2-1)**2-(2-1-1)**2==1 and abs(2-1)-abs(2-1-1)==1
    # Raising a fixed lower slope past u destroys the witness.
    assert not proof.test(G,[F(4,5)]+ell[1:],L,v)["blocked"]
    # R-C<0 alone is unsound. L=2, w=1/10, z=0, eta=1/2.
    v2=[F(1,2)]+[F(0)]*5
    test=proof.test(G,ell,F(2),v2)
    assert test["C_R"]>0 and not test["blocked"]
    assert F(1,2)*2-(1+F(1,20))**2/2==F(359,800)>0
    # The auxiliary coefficients need not be an action. The nonnegativity
    # constraint applies to w,z; signed w can reverse the bounding inequality.
    assert proof.test(G,ell,L,[F(1),F(-1,4),0,0,0,0])["strong"]
    assert not proof.test(G,ell,F(1,2),v2)["strong"]
    print("actual gain vs certificate, corrupted slope, energy and boundary cases OK")


def witness_table():
    # Independent integer comparisons with a common denominator for the recorded
    # binary64 legacy witness. Use the archived decimal slopes (not their float cast).
    seen=0
    for item,guard in proof.by_case():
        v=item["legacy"]
        floats=[F(v[0]),*map(F,v[1])]
        den=max(x.denominator for x in floats)
        n=[int(x*den) for x in floats]
        g=item["gram"]
        U=[sum(n[i]*g["entries"][i][j] for i in range(6)) for j in range(6)]
        R=sum(n[i]*U[i] for i in range(6))
        h=g["denominator"]*den
        ell=proof.json.loads(guard["slopes"],parse_float=F)[2]
        assert all(U[i+1]>h*v for i,v in enumerate(ell))
        assert U[0]*den>R>h*den*max(0,F(guard["energy"]))
        # Deliberately negate the candidate. It must now fail C>R.
        assert -U[0]*den<R
        seen+=1
    assert seen==26
    print("26 independent integer inequality and negation checks OK")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("checks disabled")
    boundaries()
    counterexamples()
    witness_table()
