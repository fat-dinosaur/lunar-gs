"""R407 无参考验收。只核实物，不载入任何灰度输入或参考。"""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
REV=HERE.parent
ROOT=REV.parents[1]
PIN="f72737765e8f41f8504a8e13ce956b143cdd59bf092f510ce987478e3f2c00ec"
PARENT="6263a3d56b4f9e42a585bdf4f83dc3b8f30f000ba7da32e9bf2b0bd747f7f51d"
FREEZE="10750fbaa493aeb2b5b58453f251127bd21838c20dfd36655771ad02ca335d6f"
ROLES=("free","pin","narrow","edge","bridge","left","tied","dual","no_anchor","no_anchor_narrow")
KEYS=("xyz","scale","quat","gray","alpha","id","parent","born")
B=(432,2880)
CORE=np.s_[34:418,1184:1696]
F,BASE,CX,CY,RX=4161.221,.176252,1445.077,216.18600000000004,1654.136
DELTA=209.059
FB=F*BASE
N=196608


def need(t,key):
    if not t:
        raise ValueError(key)


def doc(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def arr(p,*keys):
    with np.load(p,allow_pickle=False) as f:
        need(len(set(f.files))==len(f.files),"duplicate")
        return {k:f[k] for k in keys or f.files}


def num(x):
    return int(np.count_nonzero(x))


def same(x,y):
    return x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes()


def family(a):
    return "no_anchor" if a.startswith("no_anchor") else "free"


def material(root):
    loc=root/"R406"
    p=REV/"R406"
    need(sha(p/"manifest.json")==sha(loc/"manifest.json")==PIN and
         sha(REV/"R401/manifest.json")==PARENT and sha(p/"freeze.json")==FREEZE,"locks")
    a=doc(p/"manifest.json")
    old=doc(REV/"R401/manifest.json")
    freeze=doc(p/"freeze.json")
    need(a["freeze_sha256"]==FREEZE and freeze["psf"]==.30 and tuple(freeze["roles"])==ROLES
         and freeze["parent"]==old["freeze_sha256"]==sha(REV/"R401/lock.json"),"parent")
    for group in (freeze,doc(REV/"R401/lock.json")):
        for k,h in group["lf_sha256"].items():
            need(hashlib.sha256((ROOT/k).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==h,"dependency "+k)
    keys={"camera.json","native.npz","widths.npz","outcome.json"}
    keys.update(role+"/"+f for role in ROLES for f in
                ("seed.npz","direct.npz","main_left.npz","main_right.npz","check.json"))
    need(keys==set(a["files"]) and {x.relative_to(loc).as_posix() for x in loc.rglob("*")
         if x.is_file()}==keys|{"manifest.json"},"inventory")
    for k,h in a["files"].items():
        f=loc/k
        need(f.resolve()==f and sha(f)==h,k)
    report=doc(loc/"outcome.json")
    need(sha(p/"outcome.json")==sha(loc/"outcome.json") and report["freeze_sha256"]==FREEZE
         and report["peak_bytes"]<1.8*2**30 and a["total_seconds_to_manifest"]<900,"outcome")
    parts={"camera.json","native.npz"} | {k+"/"+f for k in ("free","no_anchor")
          for f in ("direct.npz","seed.npz","main_left.npz","main_right.npz")}
    need({k:old["files"][k] for k in parts}==report["source"]["R401"],"source pins")
    for k in parts|{"old/direct.npz","old/seed.npz"}:
        need(sha(root/"R401"/k)==old["files"][k],"parent "+k)
        if k in parts and not k.endswith("/seed.npz"):
            need(old["files"][k]==a["files"][k],"copy "+k)
    camera=doc(loc/"camera.json")
    c=camera["camera"]
    need(c==dict(base=BASE,cx=CX,cy=CY,fx=F,fy=F,width=B[1],height=B[0],right_cx=RX)
         and camera["core"]==[1184,34,1696,418] and camera["band_y"]==768,"calibration")
    src=doc(REV/"R384/support.json")["inputs"]
    need(src["sha256"]==report["source"]["R384_inputs"]==camera["input_hashes"]["inputs"],"rig chain")
    # R384 hashes include the canonical header. Never open a photograph member.
    aux=arr(root/"R384/inputs.npz","core","origins","rig")
    for k,v in aux.items():
        head=json.dumps(dict(shape=list(v.shape),dtype=v.dtype.str),sort_keys=True,separators=(",",":"))
        need(hashlib.sha256(head.encode()+b"\n"+v.tobytes()).hexdigest()==src["arrays"][k]["sha256"],"calibration "+k)
    need(np.array_equal(aux["core"],[1394,34,1906,418]) and
         np.allclose(aux["origins"],[[-210.,768.],[-.941,768.]],rtol=0,atol=1e-10)
         and np.allclose(aux["rig"],[3312.,432.,F,F,CX+210,CY,BASE],rtol=0,atol=1e-10),"rig")
    return report


def domains(root):
    x=arr(root/"R406/native.npz")
    code=x["code16"]
    o=code!=-3360
    need(o.shape==(384,512) and num(o)==50836 and num(~o)==145772,"native denominator")
    d=np.where(o,code.astype(float)/16,np.nan)
    need(np.array_equal(d,x["d"],equal_nan=True) and np.array_equal(d+DELTA,x["D"],equal_nan=True)
         and np.allclose(x["z"],FB/(d+DELTA),rtol=0,atol=1e-12,equal_nan=True),"native disparity")
    mask=np.zeros((2,*B),bool)
    mask[0][CORE]=True
    mask[1,34:418,18:1905]=True
    pri=np.zeros_like(mask)
    pri[0][CORE]=o
    r,col=np.nonzero(o)
    j=np.floor(col+1184+(RX-CX)-x["D"][o]+.5).astype("i8")
    pri[1,r+34,j]=True
    need(same(mask,x["loss"]) and same(pri,x["old"]) and not np.any(pri&~mask),"right mask")
    return o,mask,pri,x["D"]


def params(name,d,control,widths,h,seed,base):
    for k in ("D","z","source"):
        need(same(d[k],control[k]),name+" centre")
    expected={k:control[k].copy() for k in ("sx","sy","tau","slope")}
    if name in ("dual","left","tied","bridge"):
        l,r,t=(np.tile([.08,.90,.08],(num(h),1)) if name=="bridge" else widths[name][h.ravel()]).T
        menu=(.08,.285,.62)
        need(np.isin(l,menu).all() and np.isin(t,menu).all(),"L menu")
        if name=="tied":
            need(np.all((l==r)&(l==t)),"isotropic")
        elif name=="dual":
            need(np.isin(r,(.20,.62,.90,1.15)).all(),"R menu")
        else:
            need((r==.90).all(),"fixed r")
        expected["sx"][h]=l
        expected["sy"][h]=t
        expected["tau"][h]=r*.6
        expected["slope"][h]=np.column_stack([1.-.8*r/l,np.zeros_like(l)])
    if name=="pin":
        expected["sx"][h]=.285
        expected["sy"][h]=.285
    if name in ("edge","narrow","no_anchor_narrow"):
        move=h.copy()
        if name=="edge":
            z=d["z"]
            y,x=abs(np.diff(z,axis=0))>.01,abs(np.diff(z,axis=1))>.01
            move&=(np.pad(y,((1,0),(0,0)))|np.pad(y,((0,1),(0,0)))|
                   np.pad(x,((0,0),(1,0)))|np.pad(x,((0,0),(0,1))))
        for k in ("sx","sy","tau"):
            expected[k][move]*=.16
        scale=base["scale"].copy()
        scale[move.ravel()]*=.16
        need(same(scale,seed["scale"]) and same(base["quat"],seed["quat"]),"scales")
    for k,v in expected.items():
        need(same(d[k],v),"direct parameter "+name+" "+k)
    need(np.all(d["D"]>0) and np.max(abs(d["z"]-FB/d["D"]))<1e-12,"positive")


def geometry(s,d,proof):
    x,y,z=s["xyz"].T
    row,col=np.divmod(s["id"],512)
    need(((z>.21)&(z<120)).all() and (s["scale"]>0).all() and
         abs(np.linalg.norm(s["quat"],axis=1)-1.).max()<1.e-10,"physical")
    R=Rotation.from_quat(s["quat"][:,[1,2,3,0]]).as_matrix()
    axes=R*s["scale"][:,None,:]
    target=np.column_stack([1184+col,34+row,d["D"].ravel()])
    actual=np.column_stack([x/z*F+CX,y/z*F+CY,FB/z])
    gap=float(abs(actual-target).max())
    need(gap<=1e-8 and abs(z-d["z"].ravel()).max()<=1e-12,"axes units")
    J=np.zeros((N,3,3))
    J[:,0,0]=J[:,1,1]=F/z
    J[:,:,2]=-np.column_stack((F*x,F*y,np.full(N,FB)))/z[:,None]**2
    inv=J@axes
    g=d["slope"].reshape(-1,2)
    rest=inv[:,2]-(g[:,0,None]*inv[:,0]+g[:,1,None]*inv[:,1])
    measured=np.linalg.norm(rest,axis=1)
    scaled=np.stack((inv[:,0]/d["sx"].ravel()[:,None],inv[:,1]/d["sy"].ravel()[:,None],
                     rest/d["tau"].ravel()[:,None]),1)
    white=float(abs(scaled@scaled.transpose(0,2,1)-np.eye(3)).max())
    need(white<1.e-7 and measured.min()>0.,"Schur factor")
    for layer,p,q,t in (("seed",1.e-8,1.e-8,1.e-7),("fp32",5.e-4,5.e-5,5.e-3)):
        v=proof[layer]
        need(v["min_space_m2"]>0 and v["uvD_px"]<=p and all(v["eye"+j+"_px"]<=p and
             v["eye"+j+"_scaled"]<=q and v["eye"+j+"_white"]<=t for j in "01"),"recorded gate")
    both=[]
    for eye in (0,1):
        uv=actual[:,:2].copy()
        u0=RX if eye else CX
        uv[:,0]=(x-eye*BASE)/z*F+u0
        need((uv>=0).all() and (uv<=[2879,431]).all() and
             (abs(uv-[u0,CY])<=[.65*2880,.65*432]).all(),"bounds")
        L=inv[:,:2].copy()
        L[:,0]-=eye*inv[:,2]
        cov=L@L.swapaxes(1,2)+.30*np.eye(2)
        both.append((uv,np.linalg.inv(cov),np.sqrt(np.diagonal(cov,axis1=1,axis2=2))))
    return both,dict(max_chart_px=gap,white=white,min_variance_m2=float(s["scale"].min()**2),
                     tau_error=float(abs(measured-d["tau"].ravel()).max()),
                     tau_range=[float(measured.min()),float(measured.max())],
                     axis_min=float(s["scale"].min()),axis_max=float(s["scale"].max()),
                     slope_x=[float(g[:,0].min()),float(g[:,0].max())])


def rows_check(s,view,projection):
    # Compare only preselected horizontal cuts. Independent product, no fitting or new readout file.
    uv,A,sd=projection
    radius=np.ceil(3*sd.max(0)).astype(int)
    need(radius.max()<=8,"radius")
    max_abs=np.zeros(3)
    tested=0
    for y in (32,34,35,67,112,191,244,302,371,416,417,419):
        i=np.flatnonzero(abs(uv[:,1]-y)<=3*sd[:,1])
        x=np.floor(uv[i,0]+.5).astype("i8")[:,None]+np.arange(-radius[0],radius[0]+1,dtype="i8")
        dx=x-uv[i,0,None]
        dy=y-uv[i,1,None]
        q=A[i,0,0,None]*dx*dx+2*A[i,0,1,None]*dx*dy+A[i,1,1,None]*dy*dy
        j,k=np.nonzero((q<=9)&(x>=0)&(x<B[1]))
        p=x[j,k]
        ind=i[j]
        z=s["xyz"][ind,2]
        order=np.lexsort((ind,z,p))
        pix=p[order]
        ind=ind[order]
        a=s["alpha"][ind]*np.exp(-.5*q[j,k][order])
        cnt=np.bincount(pix,minlength=B[1])
        rank=np.arange(len(a))-np.repeat(np.cumsum(cnt)-cnt,cnt)
        w=np.zeros_like(a)
        for r in range(int(cnt.max())):
            pos=np.flatnonzero(rank==r)
            w[pos]=a[pos] if not r else w[pos-1]*(1-a[pos-1])/a[pos-1]*a[pos]
        acc=lambda val:np.bincount(pix,weights=w*val,minlength=B[1])
        opacity=acc(1.)
        moment=acc(s["xyz"][ind,2])
        depth=np.divide(moment,opacity,where=opacity>1.e-6,out=np.zeros_like(moment,dtype=float))
        for f,(name,computed) in enumerate(zip(("image","alpha","z"),(acc(s["gray"][ind]),opacity,depth))):
            max_abs[f]=max(max_abs[f],float(abs(computed-view[name][y]).max()))
        tested+=len(pix)
    need(max_abs.max()<1.e-7,"PSF or depth order "+str(max_abs))
    return dict(tested_hits=tested,errors=max_abs.tolist(),radius=radius.tolist())


def inspect_view(v,eye,s,proj,mask,prior,report,o):
    need(set(v)=={"image","alpha","z","mass"} and all(np.isfinite(x).all() for x in v.values())
         and all(v[k].shape==B for k in ("image","alpha","z")) and v["mass"].shape==(N,),"view")
    a=v["alpha"]
    z=v["z"]
    need(a.min()>=0 and a.max()<=1 and np.array_equal(z>0,a>1e-6) and z.min()>=0 and
         v["mass"].min()>=0 and abs(a[mask].sum()-v["mass"].sum())<1.e-4,"mass")
    p=report["photo"]["fixed"]
    q=report["proxy"]
    for label,m in (("fixed",mask),("old",prior),("rest",mask&~prior)):
        r=report["photo"][label]
        need(num(m)==r["n"] and num(m&(a>=.5))==r["half"] and num(m&(a>1e-6))==r["any"]
             and abs(a[m].mean()-r["mean_alpha"])<1e-10,"coverage")
    u,y=np.floor(proj[0]+.5).astype("i8").T
    target=np.full(B,np.inf)
    np.minimum.at(target,(y,u),s["xyz"][:,2])
    required=np.isfinite(target)&mask
    ok=required&(a>1.e-6)
    diff=(z[ok]-target[ok])*1000.
    need(num(required)==q["target"] and num(ok)==q["paired"] and
         abs(abs(diff).mean()-q["abs_mm"])<1.e-8 and num(abs(diff)>10)==q["gt10"],"proxy")
    geo=np.log1p(np.minimum(abs(diff),1000.)/10).sum()+num(required&~ok)*np.log(101.)
    loss=(.24*geo+.5*p["mse"]*p["n"]+.15*(p["n"]-p["half"])+.02*(p["n"]-p["any"])) if eye else geo
    need(abs(q["objective"]-loss)<1.e-7,"objective")
    out=dict(n=p["n"],half=p["half"],unread=p["n"]-p["any"],mse_reported=p["mse"],
             loss=float(loss),target=num(required),paired=num(ok),centre_mae_mm=float(abs(diff).mean()),
             mix_fraction=report["mix"]["fraction"],probe=rows_check(s,v,proj))
    if not eye:
        val=abs(z[CORE]-s["xyz"][:,2].reshape(o.shape))*1000
        for k,m in (("H",~o),("O",o)):
            valid=m&(z[CORE]>0)
            out[k]=dict(n=num(m),both=num(valid),gt10=num(valid&(val>10)),mae_mm=float(val[valid].mean()))
    return out


def audit(root):
    bundle=material(root)
    w=root/"R406"
    o,mask,prior,D=domains(root)
    old=arr(root/"R401/old/seed.npz")
    need(np.array_equal(arr(root/"R401/old/direct.npz","D")["D"],D,equal_nan=True),"old D")
    menu=arr(w/"widths.npz")
    need(set(menu)=={"dual","left","tied"},"choices")
    report=dict(lock=PIN,old=num(o),holes=num(~o),negative_or_zero=num(o&(D<=DELTA)),
                fixed=mask.sum((1,2)).tolist(),old_masks=prior.sum((1,2)).tolist(),roles={})
    for name in ROLES:
        fam=family(name)
        base=arr(root/"R401"/fam/"seed.npz")
        control=arr(root/"R401"/fam/"direct.npz")
        s=arr(w/name/"seed.npz")
        d=arr(w/name/"direct.npz")
        row=doc(w/name/"check.json")
        need(row==bundle["roles"][name] and row["parent"]==fam and set(s)==set(KEYS),"role "+name)
        for key in KEYS:
            v=s[key]
            need(len(v)==N and np.isfinite(v).all() and v.dtype==("i8" if key in KEYS[5:] else "f8"),"dtype")
            need(same(v[o.ravel()],old[key]),"O "+key)
            if key not in ("scale","quat") or name==fam:
                need(same(v,base[key]),"prefix")
        need(np.all(s["alpha"]==.96) and np.all(s["parent"]==-1) and
             np.array_equal(s["born"],(~o).ravel()) and np.array_equal(s["id"],np.arange(N))
             and same(d["D"][o],D[o]),"identity")
        params(name,d,control,menu,~o,s,base)
        projections,shape=geometry(s,d,row["audit"])
        arms=dict(shape=shape)
        for e,label in enumerate(("left","right")):
            v=arr(w/name/("main_"+label+".npz"))
            arms[label]=inspect_view(v,e,s,projections[e],mask[e],prior[e],row["views"][label],o)
            del v
        for k in ("H","O"):
            x=arms["left"][k]
            exp=row["center"][k]
            need(x["gt10"]==exp["gt_10mm"] and abs(x["mae_mm"]-exp["avg_abs_mm"])<1e-9,"deviation")
        report["roles"][name]=arms
        print("verified",name,flush=True)
        del s,projections,base,d,control
    u=report["roles"]
    h=lambda name:u[name]["left"]["H"]["mae_mm"]
    coverage=lambda name:u[name]["right"]["half"]
    report["gates"]=dict(smaller=h("dual")<h("free"),at_least_95=100*coverage("dual")>=95*coverage("free"),
                         narrow=h("dual")<=h("narrow"),bridge_refutes=h("bridge")<=h("dual") and
                         coverage("bridge")>=coverage("dual"))
    return report


def seal(path,out,first):
    data=(json.dumps(out,sort_keys=True,allow_nan=False,indent=1,ensure_ascii=False)+"\n").encode()
    if first:
        with path.open("xb") as f:
            f.write(data)
    else:
        need(path.read_bytes()==data,"changed "+path.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    seal(HERE/"audit.json",audit(args.root),args.save)
