"""E076 sealed outputs only. CPU identity/trace audit; no scoring reference or renderer."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
ROOT = REV.parents[1]
REC = REV.parent/"records"
HOME = REC/"E076"
R374 = REV/"R374"
sys.path.insert(0, str(R374))
import audit as prior

PIN = "4eb2b8025d7311399e59fa8e934b167389b05387454c4903c7a5c68cd6285e4e"
ARMS = ("keep","volume","window","plane","thin","sheet","image","repeat")
P = ("p","q","s","a","c")
LINE = ("id","parent","born")
N = 13580


def need(ok, what):
    if not ok:
        raise ValueError(what)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def doc(p):
    return json.loads(p.read_bytes(), object_pairs_hook=prior.unique_object)


def checked_arrays(p, pin, keys=None):
    blob = p.read_bytes()
    need(hashlib.sha256(blob).hexdigest()==pin, "input changed")
    with np.load(io.BytesIO(blob), allow_pickle=False) as pack:
        need(len(set(pack.files)) == len(pack.files), "duplicate npz key")
        return {k:pack[k] for k in (pack.files if keys is None else keys)}


def identical(a, b, keys):
    return all(np.array_equal(a[k], b[k]) for k in keys)


def verify_inventory(run):
    need(sha(HOME/"predictions.json")==sha(run/"predictions.json")==PIN,"wrong E076 lock")
    lock = doc(HOME/"predictions.json")
    cfg,h = lock["config"],lock["files"]
    need(len(h)==222 and len(cfg["code"])==20, "seal size")
    names = {p.relative_to(run).as_posix() for p in run.rglob("*") if p.is_file()}
    need(names==set(h)|{"predictions.json"}, "unexpected inventory")
    for where, mapping in ((run,h),(ROOT,cfg["code"])):
        for key,digest in mapping.items():
            f=where/key
            need(f.resolve(strict=True)==f and f.is_relative_to(where) and sha(f)==digest,"integrity "+key)
    for name in ("cpu","probe","ready"):
        key = name+".json"
        need(sha(R374/key)==h[key], "stage receipt "+name)
        stage = doc(R374/key)
        need(all(h.get(k)==v for k,v in stage["files"].items()), "stage seal "+name)
    need(cfg["variant"]==doc(R374/"ready.json")["variant"]=="raw" and
         not doc(R374/"probe.json")["failed"] and not any(k.startswith("protected") for k in h),
         "unexpected compatibility branch")
    old = doc(REC/"E073/predictions.json")
    for k,origin in (("base","adaptive/final.npz"), ("base_view","adaptive/final_view.npz"),
                     ("base_right","adaptive/final_right.npz"), ("camera","settings.json")):
        name = k+(".json" if k=="camera" else ".npz")
        need(h[name]==cfg["source"][name]==old["files"]["zer/"+origin],"E073 source")
    need(cfg["camera"]==doc(run/"camera.json")["camera"],"source rig")
    need(tuple(cfg["arms"])==tuple(cfg["method"])==ARMS and cfg["reuse"] is False
         and cfg["steps"]==30 and cfg["seed"]==62, "design")
    return lock


def verify_photo(polar, cfg):
    pin = doc(REC/"E073/starts.json")["source"]
    need(pin==cfg["photo"]=="c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55","photo")
    a = checked_arrays(polar/"run/inputs/A_30.npz", pin,
                       ("left","right","valid_left","valid_right","K","baseline_m"))
    k = a["K"]
    rig = cfg["camera"]
    need(rig == dict(fx=k[0,0], fy=k[1,1], cx=k[0,2]-326, cy=k[1,2]-408, width=1281, height=385,
                     base=float(a["baseline_m"])) and k[0,1]==k[1,0]==0 and
         np.array_equal(k[2],[0,0,1]),"photo calibration")
    for eye,name in enumerate(("left","right")):
        im = a[name][408:793,326:1607]
        ok = a["valid_"+name][408:793,326:1607].copy()
        need(im.shape==ok.shape==(385,1281) and ok.dtype==bool and
             ((im>=0)&(im<=4095)).all() and ok.sum()==cfg["mask"][eye],"photo mask")
        ok[:,slice(368) if eye==0 else slice(-368,None)] = False
        need(ok.sum()==cfg["loss_mask"][eye],"training support")


def projected(cam, field, stored):
    x,y,z = field["xyz"].astype(float).T
    u,v,r = prior.projection(cam, field).T
    cov = prior.covariance(field)
    G = prior.screen(cam, field, cov)["uvd"]
    rank = np.argsort(np.lexsort((field["id"], z)))
    err = max(prior.relmax(cov, stored["cov"]), prior.relmax(G, stored["G"]))
    need(err<1e-8 and np.array_equal(rank,stored["rank"]) and
         np.allclose(stored["q"], np.column_stack((u,v,u-r)),rtol=0.,atol=1e-9),
         "projected moments or ranks")
    return dict(rank=rank,cov=cov,G=G)


def difference(a, b):
    return int(np.count_nonzero(np.any(a!=b,axis=1)))


def verify(run, polar):
    run=run.resolve(strict=True)
    lock=verify_inventory(run)
    cfg,h=lock["config"],lock["files"]
    cam=cfg["camera"]
    verify_photo(polar,cfg)
    # R374 independently tests projection, covariance push-forward, fit/held decisions,
    # restart bounds, lineage, phase outputs, loss log and trainable parameter traces.
    checked=prior.audit(run,PIN)
    need(dict(ok=True,**checked)==doc(R374/"audit.json"), "R374 cross-check")
    def load(key, keys=None):
        return checked_arrays(run/(key+".npz"), h[key+".npz"], keys)
    base=load("base")
    parent=load("probe/parent")
    original=prior.covariance(base)
    fringe=((np.log(base["scale"].astype(float)) > -1.5) |
            (np.log(base["scale"].astype(float)) < -11.)).any(1)
    for eye in ("view","right"):
        need(identical(load("base_"+eye),load("probe/parent_"+eye),("z","alpha","image")),
             "E073 re-read "+eye)
    out=dict(lock=PIN,inventory=len(h),code=len(cfg["code"]),photo=cfg["photo"],
             variant=cfg["variant"],n=N,base_outside_log64=int(fringe.sum()),arms={},
             action=checked["effect"],same_init=[],original_reloaded=True)
    restart=load("ready/keep")
    need(identical(parent,restart,P+LINE),"keep restart")
    for name in ARMS:
        key="volume" if name=="repeat" else name
        cpu="cpu/"+key+"/"
        info=doc(run/cpu/"done.json")
        dec=load(cpu+"decision")
        raw=load(cpu+"state")
        moved=dec["delta"]!=0
        probe=load("probe/"+key)
        ready=load("ready/"+name)
        need(not np.any(probe["bad"]) and identical(ready,probe,P+LINE) and
             identical(ready,base,LINE) and identical(ready,restart,("a","c")),"restart "+name)
        trained=doc(run/name/"trained.json")
        need(trained["native"]==h["ready/"+name+".npz"] and trained["ready"]==h["ready.json"]
             and trained["variant"]=="raw" and all(h[name+"/"+k]==d for k,d in trained["files"].items()),
             "arm identity")
        trace,end,adam=[load(name+"/"+x) for x in ("trace","end","history")]
        need(identical(end,base,LINE) and np.array_equal(trace["step"],np.arange(31)),"timeline")
        changed={}
        for b in P:
            need(np.array_equal(trace[b][-1],end[b]) and np.array_equal(trace[b][0],ready[b])
                 and float(adam[b+"_step"].item())==30, "train block "+b)
            for suffix in ("_exp_avg","_exp_avg_sq"):
                mom=adam[b+suffix]
                need(mom.shape==ready[b].shape and np.isfinite(mom).all() and np.any(mom),
                     "Adam moment "+b)
            need((adam[b+"_exp_avg_sq"]>=0).all(), "Adam second moment")
            changed[b]=difference(end[b],ready[b])
        need(all(changed.values()) and np.isfinite(adam["heat"]).all() and
             ((adam["seen"]>=0)&(adam["seen"]<=30)).all(),"untrained or nonfinite block")
        vis=load("visibility/"+name)
        cpu_vis=load(cpu+"visibility")
        before=(cpu_vis["before"]>=.5).all(1)
        after=(cpu_vis["after"]>=.5).all(1)
        need(np.all(after[moved]) and np.isfinite(cpu_vis["after"]).all(),"invisible move")
        phases={}
        for stage in ("init","final"):
            stem=name+"/"+stage
            field=load(stem)
            saved=load(stem+"_reload")
            prior.inspect_field(field,N,base)
            prior.inspect_field(saved,N,base)
            back=prior.covariance(saved)
            geo=projected(cam,field,load(stem+"_project"))
            visible=(vis[stage]>=.5).all(1)
            need(np.isfinite(vis[stage]).all(), "nonfinite visibility")
            errors={}
            for eye in ("view","right"):
                native=load(stem+"_native_"+eye)
                official=load(stem+"_"+eye)
                v=prior.compare_view(cam,native,official)
                diff=abs(native["image"].astype(float)-official["image"])
                need(diff.mean()<.002,"reload intensity")
                errors[eye]=dict(common=v["common"],lost=v["lost"],gained=v["gained"],
                                  mean_mm=v["mean_m"]*1000,max_mm=v["max_m"]*1000)
            phases[stage]=dict(visible=int(visible.sum()),moved_visible=int(visible[moved].sum()),
                outside_log64=int(((np.log(field["scale"].astype(float)) > -1.5) |
                                  (np.log(field["scale"].astype(float)) < -11.)).any(1).sum()),
                reencoded_cov_max_rel=prior.relmax(back,geo["cov"]),reload=errors)
            if stage=="init":
                first=geo
                phases[stage]["visible_loss"]=int((after&~visible).sum())
                seen=visible
            else:
                phases[stage].update(rank_changes=int((geo["rank"]!=first["rank"]).sum()),
                    visible_loss=int((seen&~visible).sum()), visible_gain=int((~seen&visible).sum()),
                    moved_loss=int((seen&~visible&moved).sum()))
        g=info["geometry"]
        center=prior.projection(cam,raw)-prior.projection(cam,base)
        cov=prior.covariance(raw)
        actual=(np.linalg.norm(cov-original,axis=(1,2))>0)&(abs(center[:,2])>0)&(
            np.linalg.norm(raw["xyz"].astype(float)-base["xyz"],axis=1)>0)
        need(np.array_equal(actual,moved) and int(moved.sum())==lock["stats"][name]["moved"],"move")
        out["arms"][name]=dict(moved=int(moved.sum()),changed_by_block=changed,
            phases=phases,reason=info["reasons"],rank_changes=g["rank"]["changed"],
            attempts=info["details"]["attempts"],seconds_move=info["seconds"] if name!="repeat" else None,
            seconds_train=lock["stats"][name]["training_seconds"],
            max_xyz_mm=g["world_shift_mm"]["max"],max_cov_rel=g["covariance_rel"]["max"],
            max_left_rel=g["left_rel"]["max"],max_right_rel=g["right_rel"]["max"],
            visible_loss=int((before&~after).sum()),visible_gain=int((~before&after).sum()))
    for anchor,other in (("keep","plane"),("keep","thin"),("volume","image"),("volume","repeat")):
        for suffix in ("init","init_view","init_right"):
            a,b=load(anchor+"/"+suffix),load(other+"/"+suffix)
            need(identical(a,b,a.keys()),"unequal init "+other)
        a,b=load("ready/"+anchor),load("ready/"+other)
        need(identical(a,b,P+LINE),"unequal native start "+other)
        out["same_init"].append([anchor,other])
    need(checked["image_vs_volume"]["decisions_equal"] and
         checked["image_vs_volume"]["state_equal"],"equivalence")
    out["image_equivalent"]=bool(checked["image_vs_volume"]["decisions_equal"]
                                 and checked["image_vs_volume"]["state_equal"]
                                 and ["volume","image"] in out["same_init"])
    need(verify_inventory(run)==lock, "changed during checks")
    return out


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",required=True,type=Path)
    cli.add_argument("--polar",required=True,type=Path)
    args=cli.parse_args()
    result=verify(args.run,args.polar)
    with (HERE/"preflight.json").open("x",encoding="utf8",newline="\n") as fp:
        json.dump(result,fp,allow_nan=False,ensure_ascii=False,indent=1,sort_keys=True)
        fp.write("\n")
    print("E076 no-reference checks sealed")


if __name__=="__main__":
    main()
