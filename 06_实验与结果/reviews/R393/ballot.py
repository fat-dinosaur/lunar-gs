"""R393. Audit existing slots and their original exposure. No scene or prediction is written."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parent))
from check393 import ARMS,N,PHOTO,SELECT,eq,equals,load,n,need,read,save,sha,verify

H,W=385,1281
SIZE=H*W
SOURCES=dict(guard="joint",joint="joint",ncc="ncc",ncc_raw="ncc",front="front",flat="flat",color="color")
GEOM=("xyz","scale","quat")


def signature(mask):
    return hashlib.sha256(np.packbits(mask,bitorder="little").tobytes()).hexdigest()


def optics(c,s):
    xyz=s["xyz"].astype(float)
    R=Rotation.from_quat(s["quat"][:,[1,2,3,0]].astype(float)).as_matrix()
    axes=R*s["scale"][:,None,:]
    cov=axes@axes.transpose(0,2,1)
    need((s["scale"]>0).all() and np.linalg.eigvalsh(cov).min()>0,"positive axes")
    p=np.repeat(xyz[:,None],2,axis=1)
    p[:,1,0]-=c["base"]
    z=p[:,:,2]
    f=np.array([c["fx"],c["fy"]])
    uv=p[:,:,:2]/z[:,:,None]*f+[c["cx"],c["cy"]]
    jac=np.zeros((*p.shape[:2],2,3))
    jac[:,:,0,0]=f[0]/z
    jac[:,:,1,1]=f[1]/z
    jac[:,:,:,2]=-p[:,:,:2]*f/z[:,:,None]**2
    M=jac@cov[:,None]@jac.swapaxes(-2,-1)+np.eye(2)*.30
    radius=4*np.sqrt(np.diagonal(M,axis1=2,axis2=3))
    return uv,np.linalg.inv(M),np.floor(uv-radius).astype("i8"),np.ceil(uv+radius).astype("i8")


def stencil(data,i):
    uv,inv,lo,hi=data
    out=[]
    for e in (0,1):
        x,y=np.maximum(lo[i,e],0)
        w,h=np.minimum(hi[i,e]+1,[W,H])
        dx=(np.arange(x,w,dtype="i8")-uv[i,e,0])[None,:]
        dy=(np.arange(y,h,dtype="i8")-uv[i,e,1])[:,None]
        m=inv[i,e]
        q=m[0,0]*dx**2+2*m[0,1]*dx*dy+m[1,1]*dy**2
        r,t=np.nonzero(q<=16)
        loc=(r.astype("i8")+y)*W+t.astype("i8")+x+e*SIZE
        out.append((loc,np.exp(-.5*q[r,t])))
    return tuple(np.concatenate(pair) for pair in zip(*out))


def footprints(c,s):
    tail={k:s[k][N:] for k in GEOM}
    total=np.zeros(2*SIZE,dtype="i8")
    if len(tail["xyz"]):
        proj=optics(c,tail)
        for i in range(len(tail["xyz"])):
            total[stencil(proj,i)[0]]+=1
    return total.reshape(2,H,W)


def photographs(path,c):
    # The sealed package has the old prediction, not the observations needed for NCC, MAD or gain.
    need(sha(path)==PHOTO,"photo signature")
    x=read(path,"left","right","valid_left","valid_right","K","baseline_m")
    need(float(x["baseline_m"])==c["base"] and x["K"][0,2]-326==c["cx"]
         and x["K"][1,2]-408==c["cy"] and x["K"][0,0]==c["fx"] and x["K"][1,1]==c["fy"],"camera")
    crop=np.s_[408:793,326:1607]
    need(x["valid_left"][crop].all() and x["valid_right"][crop].all(),"all valid")
    return np.sqrt(np.stack([x[k][crop] for k in ("left","right")]).astype("f4")/4095.).astype(float)


def opportunities(residual):
    even=np.zeros((H,W),float)
    even[::2]=1.
    blur=lambda v:gaussian_filter(v,sigma=1.3,mode="constant")
    score=abs(blur(even*residual[0]))/np.maximum(blur(even),1.e-16)
    score[:4]=score[-4:]=0
    score[:,:52]=score[:,-4:]=0
    ys,xs=np.nonzero((score==maximum_filter(score,9)) & (score>1.e-12))
    uv,cells=[],[]
    for value,y,x in sorted(zip(-score[ys,xs],ys,xs)):
        cell=int((y-4)*8//(H-8)*16+(x-52)*16//(W-56))
        if cell not in cells and all(max(abs(x-a),abs(y-b))>4 for a,b in uv):
            uv.append([int(x),int(y)])
            cells.append(cell)
    noise=[]
    for side in residual:
        t=side[::2].ravel()
        noise.append(max(1./255,1.4826*np.median(abs(t-np.median(t)))))
    return uv,cells,noise


def ncc(obs,u,v,d):
    y=v-v%2+np.arange(-4,5,2)[:,None]
    x=u+np.arange(-4,5)
    left=obs[0,y,x].ravel()
    u0=np.floor(x-d[:,None]).astype("i8")
    u1=np.ceil(x-d[:,None]).astype("i8")
    right=(obs[1,y,u0[:,None]]+obs[1,y,u1[:,None]])*.5
    right=right.reshape(len(d),-1)
    left-=left.mean()
    right-=right.mean(1,keepdims=True)
    denom=np.linalg.norm(left)*np.linalg.norm(right,axis=1)
    return np.divide((left*right).sum(1),denom,out=np.full(len(d),-np.inf),where=denom>1.e-12)


def audit_geometry(c,u,v,bank):
    d0=np.repeat(np.arange(96,min(792,2*(u-4))+1)*.5,3)
    s0=np.resize([1.25,2.,3.],len(d0))
    fb=c["fx"]*c["base"]
    z=fb/d0
    xyz=np.column_stack([z*(u-c["cx"])/c["fx"],z*(v-c["cy"])/c["fy"],z])
    # Only the admissibility mask and the expected covariance, never a new candidate bank.
    J=np.zeros((len(z),3,3))
    J[:,0,0]=z/c["fx"]
    J[:,1,1]=z/c["fy"]
    J[:,:,2]=-xyz/d0[:,None]
    axes=J*(s0[:,None,None]*[1.,.8,.5])
    cov=axes@axes.swapaxes(1,2)
    rad=np.sqrt(np.linalg.eigvalsh(cov)).astype("f4")
    ok=np.ones(len(z),bool)
    for t in (np.float64,np.float32):
        proj=t(fb)/z.astype("f4").astype(t)
        size=np.log(rad.astype(t))
        ok&=(proj>=48)&(proj<=396)&(size.min(1)>=-11)&(size.max(1)<=-1.5)
    need(eq(ok,bank["legal"]) and eq(d0[ok],bank["ds"]) and eq(s0[ok],bank["size"]),"available slots")
    if not ok.any():
        return 0.
    need(eq(xyz[ok].astype("f4"),bank["xyz"]) and eq(rad[ok],bank["scale"]),"stored geometry")
    rot=Rotation.from_quat(bank["quat"][:,[1,2,3,0]].astype(float)).as_matrix()
    a=rot*bank["scale"][:,None,:]
    diff=np.linalg.norm(a@a.transpose(0,2,1)-cov[ok],axis=(1,2))/np.linalg.norm(cov[ok],axis=(1,2))
    need(diff.max()<1.e-6,"stored covariance")
    return float(diff.max())


def winner(bank,mode):
    d=bank["ds"]
    if not len(d):
        return None
    gain=bank["joint"][:,0]
    if mode=="ncc":
        rank=bank["ncc"]
        if not np.isfinite(rank).any():
            return None
        tied=d==d[np.argmax(rank)]
        i=int(np.argmax(np.where(tied,gain,-np.inf)))
    else:
        rank=bank[mode][:,0]
        i=int(np.argmax(rank))
    far=np.flatnonzero(abs(d-d[i])>1.)
    alt=int(far[np.argmax(gain[far])]) if len(far) else None
    return dict(slot=i,nomination=float(rank[i]),d=float(d[i]),size=float(bank["size"][i]),
                far_slot=alt,far_d=None if alt is None else float(d[alt]),
                far=max(0.,float(gain[alt])) if alt is not None else 0.,
                gain=float(gain[i]),alpha=float(bank["joint"][i,1]),gray=float(bank["joint"][i,2]))


def gate(sigma,p,r,delta):
    g=2*(p//SIZE)+((p%SIZE)//W)%2
    power=delta*delta
    sums=lambda v:np.bincount(g,weights=v,minlength=4)
    energy=sums(power)
    neff=energy**2/np.maximum(sums(delta**4),1.e-300)
    gain=sums((2*r-delta)*delta)
    floor=np.maximum(energy/4.,3.5*np.repeat(sigma,2)*np.sqrt(energy))
    reason="sparse" if np.any(neff<3) else "weak" if np.any(gain<=floor) else "pass"
    return reason,dict(effective=neff.tolist(),gain=gain.tolist(),floor=floor.tolist())


def first_pass(row,guard):
    if row["gain"]<=0:
        return "null"
    if row["alpha"]<1.e-5:
        return "alpha_limit"
    if not guard:
        return "pass"
    if row["alpha"]<.1:
        return "thin"
    if row["far"]>=.95*row["gain"]:
        return "rival"
    return row["isolated"]


def close(x,y,desc):
    need(x.keys()==y.keys() and all(np.allclose(x[k],y[k],atol=1.e-10,rtol=1.e-10) for k in x),desc)


def old_sweep(c,base,uv,atoms,sigma,residual,background):
    # Full-depth sweeps. No encoded keys, hit cache or batch cuts.
    geom=optics(c,base)
    events=[(float(z),0,int(uid),i) for i,(z,uid) in enumerate(zip(base["xyz"][:,2],base["id"]))]
    events+= [(a["z"],1,i,i) for i,a in enumerate(atoms)]
    events.sort()
    behind=np.zeros(2*SIZE)
    counts=[0,0]
    for z,is_new,_,i in reversed(events):
        if is_new:
            a=atoms[i]
            a["back"]=behind[a["p"]]
        else:
            pix,g=stencil(geom,i)
            left=n(pix<SIZE)
            counts[0]+=left
            counts[1]+=len(pix)-left
            behind[pix]+=base["alpha"][i]*g*(float(base["gray"][i])-behind[pix])
    gap=float(np.max(abs(behind-background)))
    need(gap<1.e-10,"old layers")
    front=np.ones(2*SIZE)
    anchors=np.full(SIZE,-1,dtype="i8")
    anchors[[W*y+x for x,y in uv]]=np.arange(len(uv))
    trials=np.zeros(len(uv),dtype=int)
    best=[None]*len(uv)
    for z,is_new,uid,i in events:
        if is_new:
            a=atoms[i]
            a["x"]=front[a["p"]]*a["g"]
            continue
        p,g=stencil(geom,i)
        hits=anchors[p[p<SIZE]]
        hits=hits[hits>=0]
        alpha=float(base["alpha"][i])
        if len(hits):
            trials[hits]+=1
            w=(front[p]*alpha)*g
            fit=((p%SIZE)//W%2)==0
            w2=np.square(w[fit]).sum()
            if w2>0:
                gray=float(base["gray"][i])
                r=residual[p]
                current=float(np.float32(np.clip(gray+np.sum(w[fit]*r[fit])/w2,.0002,.9998)))
                delta=w*(current-gray)
                gain=float(((2*r-delta)*delta)[fit].sum())
                if gain>0:
                    status,groups=gate(sigma,p,r,delta)
                    alt=dict(id=uid,row=i,gain=gain,support=len(p),old=gray,gray=current,
                             groups=groups,reason=status)
                    for j in hits:
                        if best[j] is None or (gain,-uid)>(best[j]["gain"],-best[j]["id"]):
                            best[j]=alt
        front[p]*=1.-g*alpha
    return gap,counts,trials,best


def score_atoms(atoms,sigma,residual):
    largest=0.
    for a in atoms:
        p,g,x,back=a["p"],a["g"],a["x"],a["back"]
        a["opacity"]=g*a["alpha"]
        a["delta"]=x*a["alpha"]*(a["gray"]-back)
        r=residual[p]
        fit=((p%SIZE)//W%2)==0
        gain=float(np.sum(((2*r-a["delta"])*a["delta"])[fit]))
        largest=max(largest,abs(gain-a["gain"]))
        need(np.isclose(gain,a["gain"],atol=1.e-10,rtol=1.e-10),"joint physical gain")
        a["isolated"],a["groups"]=gate(sigma,p,r,a["delta"])
    return largest


def combined(selected,residual,sigma):
    # Forward composition for each ray, then derive each removal from the other proposals.
    pix=np.unique(np.concatenate([a["p"] for a in selected]))
    ratio=np.ones(len(pix))
    total=np.zeros(len(pix))
    where=[np.searchsorted(pix,a["p"]) for a in selected]
    order=sorted(range(len(selected)),key=lambda j:(selected[j]["z"],j))
    for j in order:
        s=where[j]
        total[s]+=ratio[s]*selected[j]["delta"]
        ratio[s]*=1.-selected[j]["opacity"]
    info=[]
    for j,a in enumerate(selected):
        own=a["p"]
        other=np.zeros(len(own))
        prior=np.ones(len(own))
        for k in order:
            if k==j:
                continue
            b=selected[k]
            if not a["intersect"].intersection(b["intersect"]):
                continue
            _,u,v=np.intersect1d(own,b["p"],assume_unique=True,return_indices=True)
            other[u]+=prior[u]*b["delta"][v]
            prior[u]*=1.-b["opacity"][v]
        # Avoid subtracting two nearly equal numbers for fully shadowed layers.
        trans=np.ones(len(own))
        tail=np.zeros(len(own))
        for k in reversed(order):
            b=selected[k]
            if j==k or not a["intersect"].intersection(b["intersect"]):
                continue
            _,u,v=np.intersect1d(own,b["p"],assume_unique=True,return_indices=True)
            if (b["z"],k)<(a["z"],j):
                trans[u]*=1.-b["opacity"][v]
            else:
                tail[u]=b["delta"][v]+(1.-b["opacity"][v])*tail[u]
        marginal=trans*(a["delta"]-a["opacity"]*tail)
        need(np.max(abs(total[where[j]]-other-marginal),initial=0.)<1.e-12,"removal")
        info.append(gate(sigma,own,residual[own]-other,marginal))
    return info,pix,total


def decision(arm,rows,pool,refs,residual,sigma):
    if arm=="keep":
        need(not rows,"keep attempted")
        return [],np.zeros(0,dtype="i8"),np.zeros(0)
    guards=arm not in ("joint","ncc_raw")
    selected=[]
    for j in sorted(range(len(rows)),key=lambda j:(-pool[j]["gain"],j)):
        row,a=rows[j],pool[j]
        need(row["anchor"]==j and all(row[k]==a[k] for k in refs[j]),"nomination "+arm)
        need(row["isolated"]==a["isolated"] and row["support"]==a["support"],"support")
        close(row["groups"],a["groups"],"evidence "+arm)
        reason=first_pass(a,guards)
        if reason=="pass":
            hits=[idx for idx,b in enumerate(selected) if not a["intersect"].isdisjoint(b["intersect"])]
            need(hits==row["overlap"],"overlap")
            if hits and guards:
                test=combined(selected+[a],residual,sigma)[0]
                failed=[i for i,(status,_) in enumerate(test) if status!="pass"]
                if failed:
                    reason="conflict"
                    need(failed==row["failed"],"conflict")
                    for i,data in zip(failed,row["recheck"],strict=True):
                        need(data["reason"]==test[i][0],"recheck reason")
                        close(data["groups"],test[i][1],"recheck")
            if reason=="pass":
                reason="birth"
                need(row["order"]==len(selected),"addition order")
                selected.append(a)
        need(reason==row["reason"],"veto "+arm+str(j))
    stats,pix,delta=combined(selected,residual,sigma)
    for atom,(reason,groups) in zip(selected,stats,strict=True):
        row=rows[atom["anchor"]]
        need(row["after"]==reason and (not guards or reason=="pass"),"final")
        close(row["final"],groups,"final leave-one-out")
    return selected,pix,delta


def material(atom,residual):
    # Independent 2D active-set fit of the nominated physical slot before storage.
    p=atom["p"]
    use=((p%SIZE)//W%2)==0
    x=atom["x"][use]
    back=atom["back"][use]
    r=residual[p[use]]
    A=np.column_stack((-x*back,x))
    choices=[]
    for u,v in (((0.,0.),(.95,0.)),((0.,0.),(.95,.95)),((.95,0.),(.95,.95))):
        diff=np.subtract(v,u)
        w=A@diff
        bound=np.clip(((r-A@u)@w)/(w@w),0.,1.) if w@w>0 else 0.
        choices.append(u+bound*diff)
    sol=np.linalg.lstsq(A,r,rcond=None)[0]
    if 0<=sol[1]<=sol[0]<=.95:
        choices.append(sol)
    def cost(q):
        return np.square(r-A@q).sum()
    optimum=min(choices,key=lambda q:(cost(q),q[0]))
    a,b=optimum
    v=float(np.float32(a))
    g=float(np.float32(np.clip(b/a if a>0 else 0.,.0002,.9998)))
    alternative=cost((v,v*g))
    actual=cost((atom["alpha"],atom["alpha"]*atom["gray"]))
    return v==atom["alpha"] and g==atom["gray"],float(actual-alternative)


def audit(sel,run,photo):
    manifest,_,_=verify(sel,run)
    c=manifest["config"]["camera"]
    base=read(run/"base.npz")
    obs=photographs(photo,c)
    background=read(sel/"source.npz")["image"]
    residual=obs-background
    anchors=load(sel/"anchors.json")
    uv,cells,sigma=opportunities(residual)
    need(uv==anchors["uv"] and cells==anchors["cells"] and sigma==anchors["sigma"],"anchors")
    claims={key:[] for key in dict.fromkeys(SOURCES.values())}
    atoms=[]
    worst_geometry=0.
    max_corr=0.
    raw=legal=0
    for j,(u,v) in enumerate(uv):
        bank=read(sel/"bank"/("%03d.npz"%j))
        worst_geometry=max(worst_geometry,audit_geometry(c,u,v,bank))
        need(len(bank["ds"])==anchors["legal"][j] and len(bank["legal"])==anchors["raw"][j],"grid")
        legal+=len(bank["ds"])
        raw+=len(bank["legal"])
        corr=ncc(obs,u,v,bank["ds"])
        valid=np.isfinite(corr)
        need(eq(valid,np.isfinite(bank["ncc"])) and int(np.argmax(corr))==int(np.argmax(bank["ncc"])),"NCC ties")
        max_corr=max(max_corr,float(np.max(abs(corr[valid]-bank["ncc"][valid]),initial=0)))
        need(max_corr<=1.e-12,"NCC")
        local={}
        for mode in claims:
            win=winner(bank,mode)
            need(win is not None,"locked nonempty bank")
            win.update(anchor=j,u=u,v=v)
            claims[mode].append(win)
            i=win["slot"]
            if i not in local:
                geom={key:bank[key][i:i+1].copy() for key in GEOM}
                p,g=stencil(optics(c,geom),0)
                a=local[i]=dict(**win,p=p,g=g,z=float(geom["xyz"][0,2]),geom=geom,
                                intersect=set(p.tolist()),support=[n(p<SIZE),n(p>=SIZE)])
                atoms.append(a)
    # Use shared geometry per unique anchor/slot, keeping nomination score specific to the ablation.
    print("checked banks",len(uv),raw,legal,flush=True)
    gap,counts,choices,best=old_sweep(c,base,uv,atoms,sigma,residual.ravel(),background.ravel())
    need(counts==anchors["events_by_eye"],"events")
    for j,(alt,ref) in enumerate(zip(best,anchors["retint"],strict=True)):
        need(choices[j]==ref["choices"],"old choices")
        if alt is None:
            need(ref["reason"]==("no_support" if not choices[j] else "no_positive"),"old null")
        else:
            need(all(alt[k]==ref[k] for k in ("reason","id","row","gray","old","support"))
                 and abs(alt["gain"]-ref["gain"])<1.e-10,"old color")
            close(alt["groups"],ref["groups"],"old evidence")
    err=score_atoms(atoms,sigma,residual.ravel())
    fit=[material(a,residual.ravel()) for a in atoms]
    registry={(a["anchor"],a["slot"]):a for a in atoms}
    data=dict(anchors=len(uv),raw=raw,legal=legal,unique_slots=len(atoms),
              active_set_same=sum(v for v,x in fit),max_active_set_gain_gap=max(abs(x) for v,x in fit),
              original=gap,gain_error=err,covariance_relative=worst_geometry,correlation_error=max_corr,
              old_events=counts,old_trials=int(sum(choices)),
              old_identities=len(set(v["id"] for v in best if v is not None)),
              old_pass=sum(v is not None and v["reason"]=="pass" for v in best),roles={})
    print("checked layer contributions",len(atoms),data["active_set_same"],data["max_active_set_gain_gap"],flush=True)
    ref_vis=read(sel/"keep/cpu.npz","visibility")["visibility"]
    orig_valid=(ref_vis>=.5).all(1)
    for arm in ARMS:
        folder=sel/arm
        method=SOURCES.get(arm)
        info=manifest["roles"][arm]
        trace=load(folder/"trace.json")
        proposals=[dict(registry[(v["anchor"],v["slot"])],**v) for v in claims.get(method,[])]
        chosen,loc,delta=decision(arm,trace,proposals,claims.get(method),residual.ravel(),sigma)
        need(dict(Counter(v["reason"] for v in trace))==info["reasons"],"veto totals")
        state=read(folder/"state.npz")
        need(equals(state,base,N) and len(state["id"])==N+len(chosen) and
             np.array_equal(state["id"][N:],base["id"].max()+np.arange(1,len(chosen)+1))
             and (state["parent"][N:]==-1).all() and (state["born"][N:]==121).all(),"added identities")
        cf=load(folder/"counterfactual.json")
        strict=tie=0
        for i,atom in enumerate(chosen):
            need(all(eq(state[k][N+i:N+i+1],atom["geom"][k]) for k in GEOM)
                 and all(float(state[k][N+i])==atom[k] for k in ("alpha","gray")),"stored material")
            j=atom["anchor"]
            alt=best[j]
            g=sum(atom["groups"]["gain"])
            ok=alt is not None and alt["reason"]=="pass"
            if ok:
                old=sum(alt["groups"]["gain"])
                strict+=int(old>g)
                tie+=int(old==g)
            need(bool(ok and old>=g)==cf["retint"][i]["explains"],"retint evidence")
        diag=load(folder/"diagnostic.json")
        fast=read(folder/"prediction.npz")["image"]
        cpu=read(folder/"cpu.npz")
        B=float(np.max(abs(fast-cpu["image"])))
        need(info["diagnostic"]==diag and diag["tolerance"]==1.e-7 and diag["A"]["ok"]
             and diag["B"]["ok"] and B==info["naive_error"]<=1.e-7 and
             all(v["max_abs"]==0 and v["finite"] for v in diag["A"]["eyes"]),"locked A/B")
        expected=np.zeros_like(background)
        expected.ravel()[loc]=delta
        err=float(np.max(abs((fast-background)-expected)))
        need(err<1.e-10,"update algebra")
        visible=(cpu["visibility"]>=.5).all(1)
        need(n(visible[N:])==info["visibility"]["new_both"] and
             n(orig_valid&~visible[:N])==info["visibility"]["lost"],"mass claims")
        hits=footprints(c,state)
        need(eq(hits>0,cpu["footprint"]) and int(hits.sum())==info["total_support"],"footprint")
        rec=footprints(c,read(run/arm/"init_reload.npz"))
        first=hits[0]>0
        data["roles"][arm]=dict(veto=info["reasons"],added=len(chosen),strict_retint=strict,tie=tie,
            final_fail=sum(v.get("after","pass")!="pass" for v in trace),support=n(first),
            signature=signature(first),recoded_xor=n(first!=(rec[0]>0)),weak=n(~visible[N:]),
            old_lost=n(orig_valid&~visible[:N]),formula_error=err,locked_B=B)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("sel","run","photo"):
        p.add_argument(name,type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    save(audit(args.sel,args.run,args.photo),"ballot.json",args.save)
