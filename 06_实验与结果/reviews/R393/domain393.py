"""在任何扫描读入前冻结每一对新增核的左眼足迹、支持与实际重读差。"""
import argparse
from pathlib import Path
import sys
import numpy as np

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import check393 as chk
from check393 import n,need,read,load,save,ARMS,JOBS,PRED,origin,N
from ballot import signature,footprints,H,W,optics,stencil


def bands():
    y,x=np.ogrid[408:793,326:1607]
    slots={str(k):(x>=800)&(x<1575)&(y>=k)&(y<k+64) for k in (480,672)}
    return dict(pooled=slots["480"]|slots["672"],**slots)


def masks(run):
    p=load(run/"predictions.json")
    ballot=load(D/"ballot.json")["roles"]
    c=p["config"]["camera"]
    out={}
    for a in ARMS:
        v=read(run/"cpu"/a/"state.npz")
        hits=footprints(c,v)[0]>0
        alt=footprints(c,read(run/a/"init_reload.npz"))[0]>0
        need(n(hits^alt)==ballot[a]["recoded_xor"]==0 and signature(hits)==ballot[a]["signature"],
             "start mask")
        out[a]=hits
    return out


def valid(v):
    return np.isfinite(v["z"]) & (v["z"]>0) & (v["alpha"]>0) & (v["alpha"]<=1)


def impact(x,y):
    """Ordered candidate x relative to control y, with original float32 equality."""
    a,b=valid(x),valid(y)
    shared=a & b
    changed=shared & (x["z"]!=y["z"])
    return dict(changed=changed,large=shared & (abs(x["z"].astype(float)-y["z"])*1000>.1),
                add=a&~b,loss=b&~a,alpha_only=shared & ~changed & (x["alpha"]!=y["alpha"]),
                both=shared)


def view(run,key):
    phase="init" if key in ARMS else "final"
    return read(run/key/(phase+"_view.npz"),"alpha","z")


def certificate(sel,run):
    _,ready,p=chk.verify(sel,run)
    windows=bands()
    need(n(windows["pooled"])==99200,"address grid")
    windows["crop"]=np.ones((H,W),bool)
    fp=masks(run)
    out=dict(lock=PRED,starts={},unions={},readouts={})
    c=p["config"]["camera"]
    for role in ARMS:
        state=read(run/"cpu"/role/"state.npz")
        num=len(state["id"])-N
        centres={k:0 for k in windows}
        touch={k:0 for k in windows}
        if num:
            box=optics(c,{k:state[k][N:] for k in ("xyz","quat","scale")})
            for i in range(num):
                x,y=np.rint(box[0][i,0]).astype(int)
                loc=stencil(box,i)[0]
                loc=loc[loc<H*W]
                for k,w in windows.items():
                    centres[k]+=int(w[y,x])
                    touch[k]+=int(w.ravel()[loc].any())
        out["starts"][role]=dict(centres=centres,touch=touch,area={k:n(w&fp[role]) for k,w in windows.items()},
                                  sha=signature(fp[role]))
        if role!="guard":
            a,b=fp["guard"],fp[role]
            out["unions"][role]=dict(sha=signature(a|b),sizes={
                k:[n(w&a&~b),n(w&a&b),n(w&b&~a),n(w&(a|b))] for k,w in windows.items()})
    for j in range(-1,len(ready["orders"])):
        role=lambda k:k if j<0 else f"b{j}_"+ready["mapping"][k]
        g=view(run,role("guard"))
        for tag in (ARMS if j<0 else JOBS):
            if tag=="guard":
                continue
            stats=impact(g,view(run,role(tag)))
            u=fp["guard"]|fp[origin(tag)]
            out["readouts"][role(tag)]={k:{**{name:n(w&v) for name,v in stats.items()},
                "changed_in":n(w&u&stats["changed"]),"large_in":n(w&u&stats["large"])}
                for k,w in windows.items()}
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--save",action="store_true")
    a=p.parse_args()
    save(certificate(a.selection,a.run),"domain.json",a.save)
