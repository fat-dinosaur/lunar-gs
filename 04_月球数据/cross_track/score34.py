"""Locked holdouts, native-access checks and matched diagnostics for E034."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from math import fsum
from statistics import median

import scan34 as s
from scan34 import require,np,CODES,WINDOWS,WIDTHS,OFFSET,PARTS,PIDS,x
NA="NA"


def enough(v):
    return bool(v) and v[3] is not None


def result(p):
    j,a,b=p
    good=enough(a) and enough(b)
    both=bool(good and min(a[2],a[3],b[2],b[3])>=.96 and abs(a[0]-b[0])<=4.)
    high=bool(j and j[2]>=.96)
    require(not both or high,"witness without joint score")
    return dict(label=j[0] if j else NA,joint=j[2] if j else NA,high=int(high),
                a_label=a[0] if a else NA,b_label=b[0] if b else NA,
                a_train=a[2] if a else NA,b_train=b[2] if b else NA,
                a_test=a[3] if enough(a) else NA,b_test=b[3] if enough(b) else NA,
                tested=int(good),score=min(a[3],b[3]) if good else -1.,
                gap=abs(a[0]-b[0]) if a and b else NA,witness=int(both))


def split(k):
    return tuple(j for j in WINDOWS if abs(j-k)>1)


def fold(only_training,m):
    """No input for the held-out window or its neighbours."""
    def objective(t):
        vals=[item[t]["peak"][m][0] for item in only_training]
        return median(a[2] if a else -1. for a in vals)
    values={t:objective(t) for t in OFFSET}
    t=max(OFFSET,key=lambda u:(values[u],-abs(u),-u))
    return t,values[t],sum(v==values[t] for v in values.values())


def valid_point(f,n,h,with_transfer):
    require((not f and not n) or
            (n>0 and len(f)==3+int(with_transfer) and f[0] in h and
             type(f[1]) is int and 1<=f[1]<=n and -1.<=f[2]<=1.),"winner")
    if with_transfer and f and enough(f):
        require(-1.<=f[3]<=1.,"cross correlation")


def load(folder,k,w):
    doc=json.loads(s.path(folder,k,w).read_bytes())
    h=set(s.grid(k).tolist())
    n=len(h)
    require((doc["k"],doc["width"],doc["n"])==(k,w,n) and
            np.allclose(doc["direction"],s.direction(),atol=1e-14,rtol=0.) and
            [u["t"] for u in doc["rows"]]==list(OFFSET),"domain")
    for row in doc["rows"]:
        require(len(bytes.fromhex(row["signature"]))==32 and len(row["peak"])==8,"digest or D4")
        a,b,j=row["counts"]
        require(max(0,a+b-n)<=j<=min(a,b)<=max(a,b)<=n,"texture")
        for joint,u,v in row["peak"]:
            valid_point(joint,j,h,False)
            valid_point(u,a,h,True)
            valid_point(v,b,h,True)
            if joint:
                require(joint[2]<=min(u[2],v[2])+1e-12,"joint peak too high")
            for z,other in ((u,v),(v,u)):
                if enough(z):
                    require(joint and z[3]<=other[2]+1e-12 and
                            min(z[2:])<=joint[2]+1e-12,"test score")
        if row["t"]==0:
            prev=json.loads(x.path(s.SOURCE/"E033/panels",k,w).read_bytes())
            require(row["signature"]==prev["digest_1e9"] and
                    [a,b,j]==[prev[key] for key in ("ok7","ok6","ok_both")],"E033")
            for code,m in zip(CODES,row["peak"],strict=True):
                for key,new in zip(("joint","7","6"),m,strict=True):
                    old=prev["pairs"][code][key]
                    require(bool(new)==(old is not None),"old winner")
                    if old:
                        require(new[0]==old["label"] and new[1]==old["ties"] and
                                abs(new[2]-old["score"])<=1e-9,"old rank")
                        if key!="joint":
                            a0,b0=new[3],old["transfer"]
                            require(a0==b0 or (a0 is not None and b0 is not None
                                    and abs(a0-b0)<=1e-9),"old test")
    ranges=[doc["lines"],[min(row["lines"][0] for row in doc["rows"]),
                          max(row["lines"][1] for row in doc["rows"])]]
    old=json.loads((s.SOURCE/"E032/windows"/f"k{k+7:02d}.json").read_bytes())
    for span,pid in zip(ranges,PIDS,strict=True):
        lo,hi=old["quality"][pid]["bounds"][:2]
        require(lo<=span[0]<=span[1]<hi,"native lines")
    return {row["t"]:row for row in doc["rows"]},ranges


def panel(folder,w):
    allk={k:load(folder,k,w) for k in WINDOWS}
    data={k:d for k,(d,_) in allk.items()}
    sep={}
    for k in WINDOWS:
        sep[k]=[]
        for i in range(2):
            x0,x1=allk[k][1][i]
            gap=min(max(x0-allk[j][1][i][1],allk[j][1][i][0]-x1)-1 for j in split(k))
            require(gap>=0,"overlapping held native lines")
            sep[k].append(gap)
    return data,sep


def select(data):
    return {k:[fold([data[j] for j in split(k)],m) for m in range(len(CODES))]
            for k in WINDOWS}


def audit_group(args):
    k,w,row_table,choices=args
    h=s.grid(k)
    left,right=s.data(k)
    a,_,first=s.value(k,w,0,h,*left,px=True)
    # Lookup for all selected training indices, on each camera separately.
    all_support={}
    chosen={0,*[t[0] for t in choices]}
    for tau in sorted(chosen):
        b,lines,second=s.value(k,w,tau,h,*right,px=True)
        recap=s.summarize(k,w,tau,h,a,b)
        recap["lines"]=list(lines)
        row=row_table[tau]
        require(s.x.encode(recap)==s.x.encode(row),"replay disagrees")
        spans={}
        for j in range(2):
            indices={int(np.searchsorted(h,p[j+1][0])) for p in row["peak"] if p[j+1]}
            tables=[x.shared(img,cam[1].raw.size,j,indices) for img,cam in
                    zip((first,second),(left,right),strict=True)]
            spans[str(7-j)]=[None if not p[j+1] else
                              [t[int(np.searchsorted(h,p[j+1][0]))] for t in tables]
                              for p in row["peak"]]
        all_support[str(tau)]=spans
    print("support checked",w,k,len(chosen),flush=True)
    return k,all_support


def full_support(folder,out,workers=2):
    require(out==out.resolve() and out.parent==s.STORE and not out.exists(),"new audit folder")
    out.mkdir()
    for w in WIDTHS:
        d,_=panel(folder,w)
        choices=select(d)
        jobs=[(k,w,d[k],choices[k]) for k in WINDOWS]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for k,spans in pool.map(audit_group,jobs):
                s.save(s.path(out,k,w),x.encode(dict(k=k,width=w,support=spans)))


if __name__=="__main__":
    full_support(s.STORE/"offset01",s.STORE/"check01",3)
