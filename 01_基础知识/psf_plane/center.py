"""Certified support of the two centered horizontal readings. Standard library only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"06_实验与结果"/"reviews"/"R049"))
from rational import Q, ERROR, HALF, cdf, kernel, dot, product, norm, inverse, bracket

T=Q(1,4)
R=Q(1,10**24)


def nodes(r,s):
    return [T-t for t in reversed(r)] + ([T] if s==1 else []) + [T+t for t in r]


def field(r,s):
    jumps=nodes(r,s)
    weights=[-2*(-1)**k for k in range(len(jumps))]
    def b(x):
        return 1+dot(weights,[cdf(x-u) for u in jumps])
    jac=[]
    err=[]
    for i in range(len(r)):
        err.append(b(i)-s*b(i+HALF))
        row=[]
        for z,w in zip(r,weights[-len(r):],strict=True):
            def derivative(x):
                return w*(s*kernel(x-T+z)-kernel(x-T-z))
            row.append(derivative(i)-s*derivative(i+HALF))
        jac.append(row)
    return b,err,inverse(jac)


def primal(m,s):
    k=m+1
    offset=Q(1,2) if s<0 else Q(17,20)
    r=[j+offset for j in range(k)]
    if m>4:
        r=[j+HALF*(s>0)+(Q(".3") if s>0 else Q(".41"))*Q(".6")**j
           +(Q(".21") if s>0 else Q(".31"))*HALF**(m-j) for j in range(k)]
    scale=10**33
    for iteration in range(12):
        b,err,d=field(r,s)
        step=product(d,err)
        if max(map(abs,step)) < R/4:
            break
        r=[Q(round((t-u)*scale),scale) for t,u in zip(r,step,strict=True)]
    else:
        raise ValueError("No certificate candidate")
    pts=nodes(r,s)
    n=len(pts)
    assert r[0]>R and all(v-u>2*R for u,v in zip(pts,pts[1:]))
    delta=max(map(abs,step))+norm(d)*4*n*ERROR
    slope=norm(d)*8*k*(R+ERROR)
    assert slope<1 and delta+slope*R<R
    obj=(b(1)-b(-1))/4
    radius=n*(R+ERROR)
    assert abs(obj)>radius
    return r,1 if obj>0 else -1,(abs(obj)-radius,abs(obj)+radius)


def dual(r,s,orientation):
    k=len(r)
    m=k-1
    j=range(-m,m+1)
    h=[int(i==1)-int(i==-1) for i in j]
    a=[]
    b=[]
    for t in r:
        lft=[kernel(T+t-i) for i in j]
        rgt=[kernel(T+t-i-HALF) for i in j]
        eq=[u-s*v for u,v in zip(lft,rgt)]
        a.append([eq[m]]+[eq[m-i]+eq[m+i] for i in range(1,k)])
        b.append(-dot(h,[u+s*v for u,v in zip(lft,rgt)])/2)
    inv=inverse(a)
    z=product(inv,b)
    da=2*len(j)*(R+ERROR)
    db=2*(R+ERROR)
    assert da*norm(inv)<1
    dp=norm(inv)*(db+da*max(map(abs,z)))/(1-da*norm(inv))
    p=[u*HALF+z[abs(i)] for i,u in zip(j,h)]
    c=[x for v,u in zip(p,h) for x in (v,s*(u-v))]
    heights=[]
    for i,(u,v) in enumerate(zip(c+[0],[0]+c)):
        if s==1 and i%2==1 and h[i//2]==0:
            assert u+v==0
            continue
        assert abs(u+v)>2*dp
        heights.append(u+v)
    pts=nodes(r,s)
    changes=sum(u*v<0 for u,v in zip(heights,heights[1:]))
    assert changes==len(pts)
    tests=[pts[0]-1]+[(x+y)/2 for x,y in zip(pts,pts[1:])]+[pts[-1]+1]
    margin=[]
    for i,x in enumerate(tests):
        val=dot(c,[kernel(x-u) for v in j for u in (v,v+HALF)])
        margin.append(orientation*(-1)**i*val-len(c)*dp-ERROR*sum(map(abs,c)))
    assert min(margin)>0
    return (sum(map(abs,c))+len(c)*dp)/2,changes


def certify(m,s):
    r,orientation,interval=primal(m,s)
    noise,changes=dual(r,s,orientation)
    lo,hi=interval
    print("center",m,s,"roots",changes,bracket(lo,False,20),bracket(hi,True,20),
          "noise <",bracket(noise,True,10))
    return lo,hi,noise


if __name__=="__main__":
    for m in (1,2,3,4,8,12,16):
        for s in (-1,1):
            certify(m,s)
