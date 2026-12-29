"""Post-hoc checks connecting the original denominator to the PC7 comparison set."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hashlib import sha256
import numpy as np
from source import station, parser, verify, check
from features import retrieve, subset, flags, strong
from ledger import groups, REG, REASONS, TABLE


def signatures(a,data):
    payload = sha256()
    for f in data.values():
        payload.update(memoryview(f))
    return dict(station=a.s,Q=len(a.idx),probed=int(subset(a).sum()),sha256=payload.hexdigest())


def links(a,data):
    j,k = a.lamps
    c = groups(*data["main"])
    full = a.reg>0
    fine = (j.layer==1)&(k.layer==1)
    geom = dict(all=full,L=a.reg==1,wide=a.reg<=2,band=a.reg==2,XX=a.reg==3,uncertain=a.reg==4)
    for i,u in enumerate(a.lamps):
        main = a.band&(u.layer==1)
        other = a.lamps[1-i]
        for t,region in geom.items():
            mask = main&region
            for rule,joint in (("all",full),("SS",c==0),("both",fine),("SS_both",fine&(c==0))):
                sel = mask&joint
                n = int(sel.sum())
                def avg(z):
                    return 1000*np.mean(np.abs(z[sel]-a.z[sel])) if n else None
                yield dict(view=u.pair,terrain=t,rule=rule,n=n,
                           other_missing=int(((other.layer==0)&sel).sum()),
                           raw42_mm=avg(u.z),H_mm=avg(a.hz),PC_mm=avg(u.zpc),
                           H_gt1m=int((np.abs(a.hz[sel]-a.z[sel])>1).sum()),
                           PC_gt1m=int((np.abs(u.zpc[sel]-a.z[sel])>1).sum()))


def photo_terrain(a,data):
    reason = TABLE[data["main"][0]|data["main"][1]]
    for l in a.lamps:
        v = l.layer==1
        k = 7*(a.reg[v]-1)+reason[v]
        diff = 1000*(np.abs(a.hz[v]-a.z[v])-np.abs(l.z[v]-a.z[v]))
        high = np.abs(a.hz[v]-a.z[v])>1
        arr = [np.bincount(k,weights=w,minlength=28) for w in
               (None,high,np.maximum(diff,0),np.maximum(-diff,0))]
        for i in range(28):
            n,h,w,b = [a[i] for a in arr]
            yield dict(view=l.pair,terrain=REG[i//7],cause=REASONS[i%7],n0=v.sum(),
                       n=int(n),H_gt1m=int(h),plus_mm=w,minus_mm=b,contribution_mm=(w-b)/len(k))


def spot(a,data):
    # Independent checker's slice, not the scoring region. Recompute every label with smaller batches.
    u,v = a.lamps
    draw = ((a.y>=640)&(a.y<704))&((u.layer==1)|(v.layer==1))
    ids = np.flatnonzero(draw)
    alt = flags(a,ids,512)
    for r,src in enumerate(data.values()):
        check(np.array_equal(alt[r][:,ids],src[:,ids]),"batch mismatch",r)
    strong0,strong1 = strong(data["main"])
    mask = draw&strong0&strong1
    check(draw.sum()==44579 and mask.sum()==3330 and (strong0&draw).sum()==15981
          and (strong1&draw).sum()==9702,"external count")
    for p,l in enumerate(a.lamps):
        use = mask&(l.layer==1)
        d = 1000*(np.abs(a.hz[use]-a.z[use])-np.abs(l.z[use]-a.z[use]))
        check(d.size==(2970,2821)[p] and abs(d.sum()-(1897.3645870281,1552.299414455)[p])<1e-6,
              "external audit",l.pair)
        check((d>0).sum()==(1154,1113)[p] and (d<0).sum()==(928,794)[p],
              "external signs",l.pair)


def witnesses(a,data):
    """Only numerical residuals, first qualifying address in row-major order."""
    j,k = a.lamps
    m = a.band&(a.reg==1)&(j.layer==1)&(k.layer==1)&(groups(*data["main"])==0)
    ids = np.flatnonzero(m)
    old = np.array([l.d[ids]-a.dr[ids] for l in a.lamps])
    pc = np.array([l.pc[ids]-a.dr[ids] for l in a.lamps])
    a0,a1 = np.abs(j.d[ids]-k.d[ids]),np.abs(j.pc[ids]-k.pc[ids])
    for tag,v in (("closer_both_worse",(a1<a0)&(np.abs(pc)>np.abs(old)).all(axis=0)),
                  ("farther_both_better",(a1>a0)&(np.abs(pc)<np.abs(old)).all(axis=0)),
                  ("close_both_miss",(a1<=.25)&(np.abs(pc)>1).all(axis=0))):
        locs = np.flatnonzero(v)
        check(locs.size>0,tag,a.s)
        p = locs[0]
        yield dict(site=a.s,event=tag,total=locs.size,col=int(a.x[ids[p]]),row=int(a.y[ids[p]]),
                   raw30=old[0,p],raw270=old[1,p],pc30=pc[0,p],pc270=pc[1,p],
                   raw_abs_gap=a0[p],pc_abs_gap=a1[p])


def audit(args):
    sig,pieces,cross,examples = [],[],[],[]
    for s in "ABC":
        a = station(args,s)
        data = retrieve(a)
        sig.append(signatures(a,data))
        pieces.extend(links(a,data))
        cross.extend(photo_terrain(a,data))
        examples.extend(witnesses(a,data))
        if s=="A":
            spot(a,data)
        del a,data
    return {"flags.csv":sig,"link.csv":pieces,"light_terrain.csv":cross,"witness.csv":examples}


if __name__=="__main__":
    args = parser().parse_args()
    verify(audit(args),args.create)
