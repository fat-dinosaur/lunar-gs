"""R220, independent integer check. No NumPy, optimizer or floating arithmetic in bounds."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import json
import runpy
import sys

HERE=Path(__file__).resolve().parent
L=runpy.run_path(str(HERE.parent/"R213"/"cycles.py"))
I,S,e,D,aa,ab,ac,s1,s2,v1,v2,v3,dot,add,mul,need,sub,sq,minimum,maximum,ln=(
    L[k] for k in "I S e D a1 a2 a3 s1 s2 v1 v2 v3 dot add mul need sub sq minimum maximum ln".split())
height=L["M"]["height"]
t=I(".489")
north=s1[1]+(t-s1[2])*77/63
s3=(-(1-t.sq()-north.sq()).sqrt(),north,t)
directions=((aa,s1,v1),(ab,s2,v2))
need(D.b<S and sq(ac).b<I(".03").a**2//S,"axis")
for a,s,v in directions:
    need(sq(a).b<I(".42").a**2//S,"angle")


def hit(u,a):
    x=mul(u,e)
    z=I(0,2)
    for _ in range(9):
        z=height(add(x,mul(z,a)),1)
    return z,add(x,mul(z,a))


def factor(u,west):
    z,X=hit(u,ac)
    p=mul(-z/1024,X)
    i3=t-dot(s3,p)
    m3=v3[2]-dot(v3,p)
    out=[]
    for a,s,v in directions:
        inc=s[2]-dot(s,p)
        em=v[2]-dot(v,p)
        jac=(1-dot(a,p))/(1-dot(ac,p))
        lam=t/s[2]
        ls=lam*(s[2]+v[2])/(t+v3[2])
        flat=maximum(lam,ls) if west else minimum(lam,ls)
        w=jac*flat*inc/i3
        l=w*(i3+m3)/(inc+em)
        out.append(maximum(w,l) if west else minimum(w,l))
    return out


def parts(mm,west):
    h=I(F(mm,1000))
    a,b=(20000+mm-1)//mm,40000//mm
    l,r=(-b,-a) if west else (a,b)
    n=r-l
    # Inverse images of all potentially relevant edges, with proof of their order.
    cuts=[(h*k,-1,k) for k in range(l,r+1)]
    first,last=h*l,h*r
    k0=(1000+mm-1)//mm+1
    forbidden=set()
    starts=[]
    for j,(cam,_,_) in enumerate(directions):
        image={}
        for k in range(l-k0,r+k0+1):
            u=h*k
            z,_=hit(u,cam)
            x=u+((1-2*j)*D)*z/2
            image[k]=x
            if x.b<first.a:
                continue
            if x.a>last.b:
                continue
            need(first.b<x.a and x.b<last.a,"edge coincidence")
            cuts.append((x,j,k))
        starts.append(max(k for k in image if image[k].b<first.a))
        if west:
            for k in range(l,r):
                if image[k].b<first.a or image[k+1].a>last.b:
                    forbidden.add(2*(k-l)+j)
                else:
                    need(image[k].a>first.b and image[k+1].b<last.a,"outside")
    cuts.sort(key=lambda x:x[0].a)
    pieces=[[] for _ in range(n)]
    left=cuts[0][0]
    fl=factor(left,west)
    m=l
    for right,axis,k in cuts[1:]:
        width=right-left
        need(width.a>0,"order")
        fr=factor(right,west)
        # Linear interpolant remainder for smooth branches, not for the kink.
        pad=I(".002")*width.sq()/8
        coeff=[]
        for x,y in zip(fl,fr,strict=True):
            if west:
                coeff.append(I.raw(max(x.a,y.a),max(x.b,y.b)+pad.b))
            else:
                coeff.append(I.raw(min(x.a,y.a)-pad.b,min(x.b,y.b)))
        pieces[m-l].append((width,[2*(z-l)+j for j,z in enumerate(starts)],coeff))
        if axis==-1:
            need(m+1==k,"grid")
            m=k
        else:
            need(starts[axis]+1==k,"no skipped boundary")
            starts[axis]=k
        left,fl=right,fr
    need(all(len(v)==3 for v in pieces),"segment count")
    return pieces,forbidden


def rows(cell,R):
    if R=="inf":
        for _,indices,c in cell:
            yield list(zip(indices,c,strict=True))
    else:
        need(R=="6","contrast")
        for levels in list(product([1,6],repeat=3))[1:-1]:
            weights=[p*item[0] for p,item in zip(levels,cell,strict=True)]
            total=sum(weights)
            yield [(idx,weight/total*g) for weight,(_,indices,c) in zip(weights,cell,strict=True)
                   for idx,g in zip(indices,c,strict=True)]


def certify(parts0,west,R,primal,dual):
    pieces,forbid=parts0
    x=[v for pair in primal["w"] for v in pair]
    N=len(x)
    need(N==2*len(pieces) and all(len(k)==2 for k in primal["w"]),"length")
    for w in (x,dual):
        need(all(type(v)==int and v>=0 for v in w) and sum(w)>0,"weights")
    need(all(x[i]==0 for i in forbid),"west leakage")
    ay,by=[0]*N,[0]*N
    k=0
    # LHS and RHS scaled by S. Bound primal and dual in opposite directions.
    worst=0 if west else 4*S
    for m,cell in enumerate(pieces):
        for row in rows(cell,R):
            y=dual[k]
            ax=0
            for j,c in row:
                if 0<=j<N:
                    ax+=x[j]*(c.b if west else c.a)
                    ay[j]+=y*(c.a if west else c.b)
            by[2*m]+=y
            by[2*m+1]+=y
            bx=x[2*m]+x[2*m+1]
            if bx:
                worst=max(worst,-(-ax//bx)) if west else min(worst,ax//bx)
            elif west:
                need(ax==0,"interior leakage")
            k+=1
    need(k==len(dual),"row count")
    bound=4*S if west else 0
    for j in range(N):
        if j in forbid:
            continue
        if not by[j]:
            need(west and ay[j]>0,"dual vanished")
        elif west:
            bound=min(bound,ay[j]//by[j])
        else:
            bound=max(bound,-(-ay[j]//by[j]))
    sign=-1 if west else 1
    low=sign*ln(I.raw(worst,worst))
    high=sign*ln(I.raw(bound,bound))
    need(high.a>=low.b,"crossed")
    return I.raw(low.a,high.b)


def main():
    x=json.loads((HERE/"proposal.json").read_text(),parse_float=str)
    y=json.loads((HERE/"dual.json").read_text())
    out=["h_mm,R,pixels_each,west_lo,west_hi,east_lo,east_hi,sum_lo,sum_hi"]
    for mm in (200,300,150,120,100,80,50,20):
        geometry=[parts(mm,west) for west in (True,False)]
        for R in ("inf","6"):
            key=f"{mm}_{R}"
            a,b=[certify(g,i==0,R,x[key][i],y[key][i]) for i,g in enumerate(geometry)]
            line=",".join([str(mm),R,str(len(geometry[0][0])),*a.fmt(),*b.fmt(),*(a+b).fmt()])
            print(line,flush=True)
            out.append(line)
    return "\n".join(out)+"\n"


if __name__=="__main__":
    text=main()
    path=HERE/"bounds.csv"
    if sys.argv[1:]==["--create"]:
        with path.open("x",encoding="ascii",newline="\n") as f:
            f.write(text)
    else:
        need(path.read_text(encoding="ascii")==text,"recheck")
