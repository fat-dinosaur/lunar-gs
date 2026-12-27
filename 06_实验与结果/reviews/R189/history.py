"""First pass, address sets only. Store bitmaps strictly under the audit worktree local/."""
import argparse
import json
import time

from support import (CACHE, HERE, JOBS, PIDS, SLICES, boxes, cameras, check, clearance, corners,
                     height_sets, np, panel, position, project, reachable, sha256, span, stem, train)


def book(k,w,i,t,cam,grid,allowed):
    box=boxes(k)[i]["bounds"]
    y,b,x,r=box
    shape=b-y,r-x
    ext=[52224,-1]
    masks=np.zeros((3,*shape),bool)
    zeros=0
    min_frac=1.
    for group,sl in enumerate(SLICES):
        e,n=position(k,w,t)
        for j in range(0,len(grid),1024):
            chunk=slice(j,j+1024)
            u,v=project(cam,e[sl],n[sl],grid[chunk,None]/8.,box)
            a,c=span(v)
            ext=[min(a,ext[0]),max(c,ext[1])]
            zeros+=int(((u==np.rint(u)) | (v==np.rint(v))).sum())
            min_frac=min(min_frac,float(abs(u-np.rint(u)).min()),float(abs(v-np.rint(v)).min()))
            use=allowed[chunk,sl]
            for yx in corners(u,v,box):
                masks[group][yx]=True
                masks[2][yx[0][use],yx[1][use]]=True
    a,b,actual=masks
    check(not np.any(actual & ~(a|b)),"subset")
    summary=dict(lines=ext,sizes=[int(a.sum()),int(b.sum())],overlap=int((a&b).sum()))
    packed=np.packbits(masks.reshape(3,-1),axis=1,bitorder="little")
    return summary,packed,dict(**summary,reachable=int(actual.sum()),integer_hits=zeros,
                               min_axis_distance=min_frac,hashes=[sha256(x).hexdigest() for x in packed])


def audit(cams,bands,k,w):
    t=bands[stem(k,w)]["t"]
    prev=panel(36,k,w)
    grid,base=height_sets(k)
    check((k,w,t,len(grid),len(base))==(prev["k"],prev["width"],prev["tau"],prev["nfine"],prev["n"])
          and [base[0]/8,base[-1]/8]==prev["range_m"],"domain",k,w)
    allowed=reachable(k)
    details=[]
    cache={}
    for i,c in enumerate(cams):
        summary,packed,info=book(k,w,i,t if i else 0,c,grid,allowed)
        check(summary==prev["cameras"][i],"history",k,w,i,summary,prev["cameras"][i])
        cache[PIDS[i]]=packed
        details.append(info)
    gap=clearance(bands,k,w,[r["lines"] for r in details])
    check(gap==prev["unqueried_rows"],"E036 spacing")
    result=dict(k=k,w=w,fold=bands[stem(k,w)],fine=len(grid),labels=len(base),
                reachable_anchor_ticks=int(allowed.sum()),history_gap=gap,cameras=details)
    out=CACHE/(stem(k,w)+".npz")
    with out.open("wb") as f:
        np.savez(f,**cache,receipt=np.array(json.dumps(result,sort_keys=True)))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part",default="all",choices=["all","priority","even","odd"])
    arg=p.parse_args()
    t0=time.monotonic()
    cams=cameras()
    bands=train(cams)
    print("E034 rows PASS",min(b["edge_slack"] for b in bands.values()),flush=True)
    check(CACHE.resolve()==CACHE,"local only")
    CACHE.mkdir(exist_ok=True,parents=True)
    jobs={"all":JOBS,"priority":JOBS[:3],"even":JOBS[::2],"odd":JOBS[1::2]}
    for k,w in jobs[arg.part]:
        result=audit(cams,bands,k,w)
        print(stem(k,w),result["fine"],result["history_gap"],round(time.monotonic()-t0,2),flush=True)
