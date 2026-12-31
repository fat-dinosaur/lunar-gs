"""R412. Fixed-centre, post-hoc left-core exclusions. No per-ray output."""
from pathlib import Path
import argparse
import json
import hashlib
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
REV=HERE.parent
ROOT=REV.parents[1]
CODE=ROOT/"05_算法代码/ellipsoid_gs"
TOOL=ROOT/"04_月球数据/通用立体验证"
PINS={
    CODE/"floor89.py":"474ad4fd084b8e706a7957331cdd24bb66291253a599d97ebf5346e590c9fe18",
    TOOL/"score86.py":"29bfe9cd8ef54f8385355e10098b9949d474124661102303e1b917cb5c9c363b",
    REV/"R407/audit407.py":"5aa1a31e223ef2d1e60870fcc3676ea3ff888a7bb8fd52a551a2ed1522f1dd53",
    REV/"R407/audit.json":"a916a5c463cf693f9109a4844fd825e0e2652544a58cb46c5ce6da0d1a10ec64",
    REV/"R407/decision.json":"5bb64473b42495b9598f53c10b1087aab461adc6bbfef18c4bf213c7158f9bec"}
EXPECT={"unit":(19773,1374,44),"registered":(17013,1341,7),"global":(2574,236,0)}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def need(ok,why):
    if not ok:
        raise ValueError(why)


def doc(p):
    return json.loads(p.read_bytes())


for path,pin in PINS.items():
    need(sha(path)==pin,path.name)
sys.path[:0]=[str(CODE),str(TOOL)]
import floor89
import score86 as old

count=old.num


def bounds_error(lo,hi,target):
    # All in mm. Extra 1e-10 m beyond the outward pads of floor89.
    return (hi < target-10.0000001),(lo > target+10.0000001)


def endpoint(lo,hi):
    return np.nextafter(lo[:,4:]-hi[:,:-4],-np.inf),np.nextafter(hi[:,4:]-lo[:,:-4],np.inf)


def census(lo,hi,t,c,views,mask):
    good=mask&np.isfinite(t)
    near,far=bounds_error(lo,hi,t)
    bad=good&(near|far)
    correct=good&(abs(c-t)<=10.)
    close=good&(c<t-10)
    distant=good&(c>t+10)
    need(count(correct)+count(close)+count(distant)==count(good),"centre split")
    force=good&((hi<c-10.0000001)|(lo>c+10.0000001))
    out=dict(n=count(good),missing_reference=count(mask&~good),near=count(good&near),far=count(good&far),
             excluded=count(bad),ceiling=count(good&~bad),centre_hit=count(correct),
             hit_impossible=count(correct&bad),wrong_impossible=count(bad&~correct),
             centre_near=count(close),centre_far=count(distant),hold_excluded=count(force),
             hold_and_ref_excluded=count(bad&force))
    for label,v in (("correct",correct),("near",close),("far",distant)):
        out[label+"_to_near"]=count(v&near)
        out[label+"_to_far"]=count(v&far)
    for role,z in views.items():
        ok=good&(abs(z-t)<=10.)
        miss=good&~ok
        need(not (bad&ok).any(),"hit contradiction")
        need(not (bad&near&(z>=t-10.)).any() and not (bad&far&(z<=t+10.)).any(),"side")
        out[role]=dict(hit=count(ok),fail=count(miss),contradiction=count(ok&bad),
                       near=count(good&(z<t-10)),far=count(good&(z>t+10)),
                       possible_gain_upper=count(miss&~bad))
    return out


def toy():
    t=np.array([100.,100.,100.,100.,np.nan])
    c=np.array([100.,95.,130.,60.,120.])
    lo=np.array([90.,80.,111.,60.,5.])
    hi=np.array([90.,89.,123.,110.,150.])
    v=census(lo,hi,t,c,{"seen":hi},np.ones(5,bool))
    need(v["excluded"]==2 and v["hit_impossible"]==1 and v["wrong_impossible"]==1
         and v["ceiling"]==2 and v["seen"]["hit"]==2,"touch and sign")
    # Equal depth at both endpoints is not an assertion that any two marginal ends coexist.
    a=np.array([[0.,0.,0.,0.,5.]])
    b=a+10.
    e,f=endpoint(a,b)
    need(e.item()<=-5 and f.item()>=15,"difference cross ends")
    fixed=np.array([[1.,1.1]])
    for model in EXPECT:
        _,r,_=floor89.bound(fixed,model)
        need(r[0,1]<1.09,"two layers")
    print("synthetic OK")


def inputs(root):
    loc=root/"R406"
    au=old.pre
    need(sha(REV/"R406/manifest.json")==sha(loc/"manifest.json")==au.PIN and
         doc(REV/"R407/decision.json")["lock"]==au.PIN and
         doc(REV/"R407/audit.json")["lock"]==au.PIN,"parent")
    pins=doc(loc/"manifest.json")["files"]
    need(sha(REV/"R406/freeze.json")==doc(loc/"manifest.json")["freeze_sha256"]==au.FREEZE
         and doc(REV/"R406/freeze.json")["psf"]==.30,"filter")
    def get(key):
        p=loc/key
        need(p.resolve()==p and sha(p)==pins[key],key)
        return p
    camera=doc(get("camera.json"))
    k=camera["camera"]
    need(camera["core"]==[1184,34,1696,418] and camera["band_y"]==768
         and (k["fx"],k["fy"],k["cx"],k["cy"],k["base"])==(au.F,au.F,au.CX,au.CY,au.BASE),"camera")
    with np.load(get("native.npz"),allow_pickle=False) as f:
        o=f["code16"]!=-3360
        need(np.array_equal(o,np.isfinite(f["D"])) and count(o)==50836,"mask")
    views,checks={},{}
    master=None
    for role in ("free","dual"):
        s=au.arr(get(role+"/seed.npz"))
        d=au.arr(get(role+"/direct.npz"),"source","z","D")
        v=au.arr(get(role+"/main_left.npz"),"z","alpha")
        need(set(s)==set(au.KEYS) and all(np.isfinite(a).all() for a in s.values())
             and np.array_equal(s["id"],np.arange(196608)) and (s["parent"]==-1).all()
             and np.array_equal(s["born"],(~o).ravel()) and np.array_equal(o,d["source"]==-2)
             and (s["alpha"]==.96).all() and (s["scale"]>0).all(),"field")
        if master is None:
            master=s
            centre=d["z"]
        else:
            need(all(au.same(master[k],s[k]) for k in ("xyz","gray","alpha","born","id","parent"))
                 and au.same(centre,d["z"]),"centres")
        x,y,z=s["xyz"].T
        need(.21<z.min() and z.max()<120 and abs(z-centre.ravel()).max()<=1e-12
             and abs(au.FB/z-d["D"].ravel()).max()<1e-8,"axial")
        r,c=np.divmod(s["id"],512)
        error=max(abs(au.F*x/z+au.CX-c-1184).max(),abs(au.F*y/z+au.CY-r-34).max())
        axes=Rotation.from_quat(s["quat"][:,[1,2,3,0]]).as_matrix()*s["scale"][:,None,:]
        screen=(axes[:,:2]-(s["xyz"][:,:2]/z[:,None])[:,:,None]*axes[:,2:])*(au.F/z)[:,None,None]
        cov=screen@screen.swapaxes(1,2)
        eig=np.linalg.eigvalsh(cov)
        radius=np.sqrt(eig.max())
        marg=np.sqrt(np.diagonal(cov,axis1=1,axis2=2).max()+.30)
        need(error<=9.e-8 and eig.min()>0 and radius<=1-1e-6 and marg<=8/3-1e-6,"projection")
        z0=v["z"][au.CORE]
        a=v["alpha"][au.CORE]
        need(z0.shape==o.shape==(384,512) and (a>.95).all() and (a<=1).all()
             and (z0>0).all() and np.isfinite(z0).all(),"coverage")
        views[role]=z0
        checks[role]=dict(max_px=float(error),max_sd=float(radius),max_marginal=float(marg),
                          above10=count(abs(z0-centre)>.01))
    need(checks["free"]["above10"]==38801,"R409 old")
    return master["xyz"][:,2].reshape(o.shape),centre,views,o,checks


def preflight(root):
    z,c,views,o,check=inputs(root)
    boxes={}
    report=dict(roles=check,model={},source=PINS[CODE/"floor89.py"],lock=old.pre.PIN)
    for model,expected in EXPECT.items():
        lo,hi,_=floor89.bound(z,model)
        need(np.isfinite(lo).all() and np.isfinite(hi).all() and (lo<=hi).all(),"interval")
        escape={k:count((val<lo)|(val>hi)) for k,val in views.items()}
        need(not any(escape.values()),"readout escaped "+model)
        a,b=bounds_error(lo*1000,hi*1000,c*1000)
        need((count((a|b)&~o),count((a|b)&o),count(b))==expected,"R409 replication "+model)
        report["model"][model]=dict(centre_failed=count(a|b),outside=escape)
        boxes[model]=(lo*1000.,hi*1000.)
        print(model,"inside",escape,count(a|b),flush=True)
    return report,c*1000.,{k:v*1000. for k,v in views.items()},o,boxes


def release():
    names=[p.relative_to(ROOT).as_posix() for p in (Path(__file__).resolve(),HERE/"PLAN.md",HERE/"pre.json")]
    subprocess.check_output(["git","ls-files","--error-unmatch","--",*names],cwd=ROOT)
    need(not subprocess.check_output(["git","status","--porcelain","--",*names],cwd=ROOT),"freeze first")


def study(root,write,score):
    pre,c,views,o,boxes=preflight(root)
    if not score:
        old.pre.seal(HERE/"pre.json",pre,write)
        return
    release()
    need(doc(HERE/"pre.json")==pre,"gate")
    record=REV/"R391/receipt.json"
    need(sha(record)==old.RECEIPT,"reference source")
    truth=old.FB/(old.reference(root/"R391/disp0.pfm",doc(record))+old.DELTA)
    ref=np.isfinite(truth)
    need(count(ref&~o)==145316 and count(ref&o)==50380,"support")
    def edge(a):
        return a[:,4:]-a[:,:-4]
    left,right=o[:,:-4],o[:,4:]
    out={}
    previous={}
    for mode,(lo,hi) in boxes.items():
        a,b=endpoint(lo,hi)
        result={}
        for kind,L,U,T,C,V,groups in (
                ("point",lo,hi,truth,c,views,dict(all=np.ones_like(o),H=~o,O=o)),
                ("edge",a,b,edge(truth),edge(c),{k:edge(v) for k,v in views.items()},
                 dict(all=np.ones_like(left),OO=left&right,HH=~(left|right),mixed=left^right))):
            need(all(not ((v<L)|(v>U)).any() for v in V.values()),"endpoint bounds")
            close,far=bounds_error(L,U,T)
            if kind in previous:
                need(not ((close|far)&~previous[kind]).any(),"nesting")
            previous[kind]=close|far
            result[kind]={key:census(L,U,T,C,V,m) for key,m in groups.items()}
        for key,c0,f0,u0 in (("H",49120,46284,48089),("O",31995,32339,32208)):
            cells=result["point"][key]
            need((cells["centre_hit"],cells["free"]["hit"],cells["dual"]["hit"])==(c0,f0,u0),
                 "R407 closure")
        edge_all=result["edge"]["all"]
        need((edge_all["n"],edge_all["free"]["hit"],edge_all["dual"]["hit"])==(193530,123085,122805),
             "edge closure")
        out[mode]=result
    old.pre.seal(HERE/"limits.json",out,write)
    print("R407 closure and three models OK")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path)
    p.add_argument("--save",action="store_true")
    p.add_argument("--score",action="store_true")
    args=p.parse_args()
    toy()
    if args.root is not None:
        study(args.root.resolve(),args.save,args.score)
