"""R219 exploratory grid. Only certificate.py handles continuous guarantees."""
import json
import sys
import numpy as np
from pathlib import Path

here=Path(__file__).resolve().parent
views=json.loads((here.parents[2]/"04_月球数据/ratio_geometry/vectors.json").read_text("utf8"))[7]["views"]


def unit(x): return x/np.linalg.norm(x)


s,v=(np.array([unit(q[key]) for q in views]) for key in ('s','v'))
a=v[:,:2]/v[:,2:]
e=unit(a[0]-a[1])
rot=np.column_stack((e,[-e[1],e[0]]))
v=np.vstack((v,unit(np.r_[a.mean(0),1])))
h=s[0,2]+v[0,2]-v[2,2]
n=s[0,1]+77/63*(h-s[0,2])
s=np.vstack((s,[-np.sqrt(1-n*n-h*h),n,h]))
a,b,w=[(x[:,:2]/x[:,2:])@rot for x in (v,s,s+v)]
g=(w-b)[1]-(w-b)[0]
Q=-np.outer(g,g)/(1024*(g@(a[0]-a[1])))


def phi(x,y,C=.035,Y=20,q=Q):
    return (.5*q[0,0]*x*x+q[0,1]*x*y+.5*q[1,1]*y*y+
            C*Y*np.tanh(y/Y)*np.sin(np.pi*x/64))


def values(x,y,shift,fun=phi):
    z=2*np.exp(-(x*x+y*y)/2048)
    base=fun(x,y)
    out=[]
    for j in range(3):
        def logpart(l):
            return np.log1p((l[j,0]*x+l[j,1]*y)*z/1024)
        out.append(logpart(b)-logpart(w)+base-fun(x-a[j,0]*z,y-a[j,1]*z+(shift if j==2 else 0)))
    return out


def sixth(x,y,C=.032,Y=23):
    return phi(x,y,0)+C*y/(1+(y/Y)**6)**(1/6)*np.sin(np.pi*x/64)


def metrics(fun,shift,constant=None):
    t=np.linspace(-64,64,513)
    x,y=np.meshgrid(t,t)
    u,v,r=values(x,y,shift,fun)
    upper=np.maximum(r-u,r-v)
    lower=np.minimum(r-u,r-v)
    lo=-.04-lower.min()
    hi=.04-upper.max()
    best=(lo+hi)/2
    c=best if constant is None else constant
    maximum=np.maximum.reduce([u,v,r+c])
    minimum=np.minimum.reduce([u,v,r+c])
    floor=fun(x,y)
    middle=floor-(maximum+minimum)*.5
    def peak(arr):
        j,i=np.unravel_index(np.argmax(arr),arr.shape)
        return [x[j,i],y[j,i],arr[j,i]]
    return dict(delta=shift,upper=peak(upper),negative_lower=peak(-lower),
                old=peak(abs(u-v)),gain_interval=[lo,hi],center=best,
                best_diameter=max(abs(u-v).max(),(upper.max()-lower.min())/2),
                gain=c, diameter=peak(maximum-minimum),
                flat_ratio=np.exp(np.ptp(floor)),raw_midpoint_ratio=np.exp(np.ptp(middle)))


def main():
    rows=dict(original=metrics(phi,-.30), opposite=metrics(phi,.30),
              axial_only=metrics(lambda x,y:phi(x,y,q=np.diag([Q[0,0],0])),-.30),
              revised=metrics(sixth,-.30,.000769),
              alternate=metrics(lambda x,y:sixth(x,y,.033,22),-.30))
    def rounded(obj):
        if isinstance(obj,dict):
            return {k:rounded(v) for k,v in obj.items()}
        if isinstance(obj,list):
            return [rounded(v) for v in obj]
        return round(float(obj),10)
    result=json.dumps(rounded(dict(step=.25,h=h,rot=rot.tolist(),Q=Q.tolist(),
                                   grid=rows)),indent=2,allow_nan=False)+"\n"
    path=here/"grid.json"
    if sys.argv[1:]==["--create"]:
        with path.open("x",encoding="ascii",newline="") as f:
            f.write(result)
    if path.read_text("ascii")!=result:
        raise ArithmeticError("grid mismatch")
    for key,m in rows.items():
        print(key, m["diameter"], m["gain_interval"])


if __name__=="__main__":
    main()
