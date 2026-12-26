"""Integer and rational enclosures for R102, independent of witness search."""
from __future__ import annotations
import argparse
from fractions import Fraction as F
import json
from math import isqrt
from pathlib import Path

S = 1 << 448
Q = 10**16

def ceildiv(x, y):
    assert y > 0
    return -((-x)//y)

def fixed_pi():
    def atan(x):
        return sum((-1)**i*(S//((2*i+1)*x**(2*i+1))) for i in range(128))
    p = 16*atan(5)-4*atan(239)
    return p, 2600

def cosines(m):
    assert m >= 2 and m & (m-1) == 0
    c = 0
    for _ in range(m.bit_length()-1):
        c = isqrt((S+c)*S//2)
    table = [S,c]
    for _ in range(2,m):
        table.append((2*c*table[-1])//S-table[-2])
    quarter = table[:m]
    half = quarter + [0] + [-x for x in quarter[:0:-1]]
    return half+[-x for x in half], 4*m*m

def matrix(r):
    # Ordinary Chebyshev polynomial recurrence at x = 1 + (z + z^-1).
    # The coefficient of z^n after multiplication by z - z^-1 is F[j,n].
    prev, curr = {}, {0:1}
    mat = []
    for j in range(r):
        mat.append([curr.get(n-1,0)-curr.get(n+1,0) for n in range(1,r+1)])
        k = 1 if j == 0 else 2
        nxt = {n:k*sum(curr.get(i,0) for i in (n-1,n,n+1))-prev.get(n,0)
               for n in range(-j-1,j+2)}
        prev, curr = curr, nxt
    assert all(v>=0 for row in mat for v in row)
    assert min(mat[-1])>0
    return mat

def root3(k):
    a, b = 0, (k+1)*S
    while b-a>1:
        c=(a+b)//2
        if c**3<=k*S**3:
            a=c
        else:
            b=c
    return F(a,S),F(b,S)

def params(r):
    p, ep = fixed_pi()
    rt = isqrt(2*S*S)
    qlo = 3*S-2*(rt+1)
    qhi = 3*S-2*rt
    l=u=S
    for _ in range(r):
        l=l*qlo//S
        u=ceildiv(u*qhi,S)
    tlo = F((p-ep)*(S*S-qhi*qhi), S*S*(rt+1-S))
    thi = F((p+ep)*(S*S-qlo*qlo), S*S*(rt-S))
    return p,ep,l,u,tlo,thi

def grid_max(lo,m,k):
    # Integer radix-2 Fourier transform. Input components are exact integers.
    n = 4*m*k
    table, err = cosines(m*k)
    one = 1 << 100
    roots = [(c*one)//S for c in table]
    er = ceildiv(err*one,S)+1
    assert n*er < one//4
    def fft(seq, length):
        if not seq:
            return [(0,0)]*length
        if len(seq)==1:
            return [(seq[0],0)]*length
        a,b=fft(seq[::2],length//2),fft(seq[1::2],length//2)
        out=[None]*length
        for j,((x,y),(s,t)) in enumerate(zip(a,b)):
            step=j*(n//length)
            c=roots[step]
            v=roots[(m*k-step)%n]
            p=(s*c-t*v)//one
            q=(s*v+t*c)//one
            out[j]=(x+p,y+q)
            out[j+length//2]=(x-p,y-q)
        return out
    values=fft([0]+lo,n)
    # Per level multiply errors by at most 1+2*er/one, and add errors
    # from exact subtransform magnitudes <= sum(abs(lo)), plus floor errors.
    budget=4*n+ceildiv(4*er*n.bit_length()*sum(map(abs,lo)),one)
    return max(abs(y) for _,y in values)+budget

def repair(r,m,k,lo,mat,p,ep,ql,qu,auxiliary=False):
    assert len(lo)==m and m >= r and k>=2
    assert all(isinstance(a,int) for a in lo)
    cos, ec=cosines(m)
    # y_n = alternating target minus periodic interpolant.
    delta=[]
    for n in range(1,r+1):
        g=sum(a*cos[(m-n*j)%(4*m)] for j,a in enumerate(lo,1))
        delta.append((0 if auxiliary else r*ql*(-1)**(n-1))-g//Q)
    ey=(0 if auxiliary else r*(qu-ql))+1+ceildiv(ec*sum(map(abs,lo)),Q)
    b=0
    err=0
    fix=0
    for j,row in enumerate(mat):
        d=sum(v*delta[n]*(-1)**(j+n) for n,v in enumerate(row))
        if auxiliary:
            assert r>=3
            d+=(int(j==r-2)-int(j==r-1))*(S//2)
        mult=1 if j==0 else 2
        b+=mult*d
        err+=mult*sum(row)*ey
        fix+=abs(b)+err
    correction=F(4*fix,p-ep)
    maxgrid=grid_max(lo,m,k)
    gridbound=F(maxgrid,Q)/(1-F((p+ep)**2,32*S*S*k*k))
    return gridbound+correction,correction

def lower(rec,mat,p,ep,ql,qu):
    r,m,k,lo=rec["R"],rec["M"],rec["K"],rec["lo"]
    norm,correction=repair(r,m,k,lo,mat,p,ep,ql,qu)
    costs=[F(4*S,p-ep)]*r
    weights=mat[-1]
    if rec.get("last_w",False):
        weights=[sum((2 if j else 1)*(-1)**(r-1+j)*row[n] for j,row in enumerate(mat))
                 for n in range(r)]
        if rec.get("aux"):
            vec=rec["aux"]
            costs[-2],_=repair(r,len(vec),32,vec,mat,p,ep,ql,qu,auxiliary=True)
    assert min(weights)>0
    total=sum(weights)
    worst=F(0)
    # Each coordinate is a multiple of the alternating witness plus a
    # low-moment correction, whose cost is enclosed independently.
    overhead=F(0)
    for n,weight in enumerate(weights):
        gamma=0
        cost=0
        for j,row in enumerate(mat):
            gamma+=(-1)**j*(1 if j==0 else 2)*(row[n]*total-weight*sum(row))
            cost+=costs[j]*abs(gamma)
        e=F(r*qu,S*total)*cost
        worst=max(worst,e*total/weight)
        overhead+=2*max(0,e-F(weight,total)*norm)
    return 1/(norm+overhead),1/norm,correction,overhead,worst,costs[max(0,r-2)]

def upper(rec,mat,p,ep,ql):
    r,N,U,k=rec["R"],rec["N"],rec["U"],rec["K"]
    lam,pts=rec["lam"],rec["pts"]
    assert k>=2 and U%2==0 and U>max(r,N)
    assert len(lam)==r and all(isinstance(w,int) for w in lam)
    assert all(0<a<=N*k and a%(2*k)!=k and isinstance(a,int) and isinstance(w,int)
               for a,w in pts)
    cos,ec=cosines(k)
    d=[(-1)**i*sum(lam[j]*row[i] for j,row in enumerate(mat)) for i in range(r)]
    D=abs(sum(v*(-1)**i for i,v in enumerate(d)))
    assert D>0 and ql>0
    # cost in units where the multiplier is sum d_n sin(n xi).
    even=[(i,d[i-1]*(-1)**(i//2)) for i in range(2,r+1,2)]
    C=sum(abs(w) for _,w in pts)
    E=sum(abs(w) for _,w in even)
    # Enclose pi/4 times the coefficients on odd cardinal nodes.
    head=0
    for ell in range(1,U,2):
        x=0
        ex=0
        for n,w in even:
            x+=S*n*w//(ell*ell-n*n)
            ex+=1
        for a,w in pts:
            den=(ell*k)**2-a*a
            x-=w*a*k*cos[a%(4*k)]//den
            ex+=1+ceildiv(ec*abs(w)*a*k,abs(den))
        if ell<=r:
            x+=(-1)**(ell//2)*p*d[ell-1]//4
            ex+=1+ceildiv(ep*abs(d[ell-1]),4)
        head+=abs(x)+ex
    head_cost=F(4*head,p-ep)
    J=r+24
    tail=0
    for i in range(J):
        j=2*i+1
        den=(k*U)**j
        x=S*sum(w*(n*k)**j for n,w in even)
        x-=sum(w*cos[a%(4*k)]*a**j for a,w in pts)
        err=ec*C*(N*k)**j
        tail+=ceildiv(abs(x)+err,2*j*den)
    j=2*J+1
    for amp,node in ((E,r),(C,N)):
        tail+=ceildiv(S*amp*node**j*U*U,2*j*U**j*(U*U-node*node))
    tail_cost=F(4*tail,p-ep)
    norm=(C+head_cost+tail_cost)
    scale=F(S,r*ql*D)
    return norm*scale,tail_cost*scale

def render(x,high=False,places=9):
    base=10**places
    v=ceildiv(x.numerator*base,x.denominator) if high else x.numerator*base//x.denominator
    t=abs(v)
    return ("-" if v<0 else "")+str(t//base)+"."+str(t%base).zfill(places)

def check(rec):
    r=rec["R"]
    assert 1<=r<=96
    mat=matrix(r)
    p,ep,ql,qu,tlo,thi=params(r)
    lo,alt,fix,over,worst,auxnorm=lower(rec,mat,p,ep,ql,qu)
    hi,tail=upper(rec,mat,p,ep,ql)
    assert 0<lo<=alt<=hi
    a,b=lo/thi,hi/tlo
    c,d=root3(r)
    result=dict(R=r,M=rec["M"],N=rec["N"],U=rec["U"],K=rec["K"],
             t_lo=render(lo),alt_lo=render(alt),both_hi=render(hi,True),
             ratio_lo=render(a),ratio_hi=render(b,True),
             gain_lo=render((a-1)*(c if a>=1 else d)),
             gain_hi=render((b-1)*(d if b>=1 else c),True),
             repair_norm_hi=render(fix,True,15),all_data_cost_hi=render(over,True,15),
             dual_tail_hi=render(tail,True))
    if rec.get("last_w",False):
        result.update(aux_norm_hi=render(auxnorm,True),max_column_ratio_hi=render(worst,True),
                      dominance_hi=render(worst*hi,True),radii_equal_certified=bool(worst*hi<=1),unique_patterns_certified=bool(worst*hi<1))
    return result

def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    ap=argparse.ArgumentParser()
    ap.add_argument("witnesses",nargs="+",type=Path)
    args=ap.parse_args()
    for file in args.witnesses:
        obj=json.loads(file.read_text(encoding="ascii"))
        for rec in (obj if isinstance(obj,list) else [obj]):
            print(json.dumps(check(rec),separators=(',',':')),flush=True)

if __name__=="__main__":
    main()
