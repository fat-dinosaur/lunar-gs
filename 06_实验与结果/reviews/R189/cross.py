"""Falsification only. Reproject the other width, using no stored history bitmaps or I/F."""
import argparse
import json
import time

from support import (HERE, JOBS, OLD, NEW, PIDS, boxes, cameras, check, height_sets, np,
                     panel, position, project, sha256, stem)
from readings import KEYS, surfaces


def target(c,k,w,i):
    doc=panel(38,k,w)
    m=doc["groups"][1]["mask"]
    ix=np.flatnonzero(np.unpackbits(np.frombuffer(bytes.fromhex(m["bits"]),np.uint8),
                                  bitorder="little"))
    check(len(ix)==m["n"],"clean")
    _,dense=surfaces(k,w,doc["tau"])
    h=np.array([dense[name][ix] for name in KEYS])
    e,n=position(k,w,i*doc["tau"],NEW[ix])
    u,v=project(c,e,n,h,boxes(k)[i]["bounds"])
    return ix,h,u,v


def hits(c,k,w,i):
    # Positive tent values have both distances to an integer strictly below 1.
    ix,h,u,v=target(c,k,w,i)
    xx,yy=np.floor(u).astype(int),np.floor(v).astype(int)
    x0,x1=xx.min(),xx.max()+2
    y0,y1=yy.min(),yy.max()+2
    stamp=np.full((y1-y0,x1-x0),-1,np.int32)
    other=192-w
    t=panel(36,k,other)["tau"]*i
    e,n=position(k,other,t,OLD)
    ticks,_=height_sets(k)
    # Traverse in ascending height then anchor index. A stamp is enough to
    # exhibit a concrete address witness, independent of duplicates.
    for j in range(0,len(ticks),1536):
        ht=ticks[j:j+1536]
        x,y=project(c,e,n,ht[:,None]/8.,boxes(k)[i]["bounds"])
        cut=np.nonzero((x>x0-1)&(x<x1)&(y>y0-1)&(y<y1))
        a,b=x[cut],y[cut]
        if not len(a):
            continue
        label=(j+cut[0])*85+cut[1]
        for xp in (a.astype(int),a.astype(int)+1):
            for yp in (b.astype(int),b.astype(int)+1):
                z=(abs(a-xp)<1)&(abs(b-yp)<1)&(xp>=x0)&(xp<x1)&(yp>=y0)&(yp<y1)
                np.maximum.at(stamp,(yp[z]-y0,xp[z]-x0),label[z])
    codes=np.full(u.shape,-1,np.int32)
    where=np.zeros_like(codes)
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        a=xx+dx
        b=yy+dy
        valid=(abs(u-a)<1)&(abs(v-b)<1)
        tag=stamp[b-y0,a-x0]
        use=valid&(tag>codes)
        codes[use]=tag[use]
        where[use]=(5064*b+a)[use]
    # Resolve every positive witness back to two projected positions and strict weights.
    r,l=np.nonzero(codes>=0)
    j,p=divmod(codes[r,l],85)
    x,y=project(c,e[p],n[p],ticks[j]/8.,boxes(k)[i]["bounds"])
    ay,ax=divmod(where[r,l],5064)
    wt=(1-abs(x-ax))*(1-abs(y-ay))
    wt2=(1-abs(u[r,l]-ax))*(1-abs(v[r,l]-ay))
    check(np.all((abs(x-ax)<1)&(abs(y-ay)<1)&(wt>0)&(wt2>0)),"witness")
    example=None
    if len(j):
        first=int(np.argmax(np.minimum(wt,wt2)))
        g=r[first]
        a=l[first]
        example=dict(pid=PIDS[i],key=KEYS[g],index=int(ix[a]),dense_height=float(h[g,a]),
                     other_width=other,other_anchor=int(p[first]),other_height=float(ticks[j[first]]/8),
                     other_offset=t,uv_native=[int(ax[first]),int(ay[first])],
                     weights=[float(wt2[first]),float(wt[first])])
    return codes>=0,example


def run():
    before=json.loads((HERE/"audit.json").read_bytes())["panels"]
    cams=cameras()
    out=[]
    t0=time.monotonic()
    for k,w in JOBS:
        prior=next(q["diagnostics"] for q in before if (q["k"],q["w"])==(k,w))
        first,ex1=hits(cams[0],k,w,0)
        second,ex2=hits(cams[1],k,w,1)
        joined=first|second
        clear=int((~joined.any(0)).sum())
        check(joined.shape==(8,prior["clean"]) and clear==prior["cross_width"],"cross-width",k,w)
        row=dict(k=k,width=w,n=joined.shape[1],common=clear,all_hit=int(joined.all(0).sum()),
                 clear_per_candidate=[int(x) for x in (~joined).sum(1)],
                 tracks=[int(x.any(0).sum()) for x in (first,second)],examples=[ex1,ex2])
        out.append(row)
        print(stem(k,w),clear,row["all_hit"],row["tracks"],round(time.monotonic()-t0,1),flush=True)
    return dict(keys=KEYS,results=out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    data=(json.dumps(run(),sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    dest=HERE/"cross.json"
    if args.record and not dest.exists():
        with dest.open("xb") as f:
            f.write(data)
    check(dest.read_bytes()==data,"cross summary")
    print("PASS",sha256(data).hexdigest())
