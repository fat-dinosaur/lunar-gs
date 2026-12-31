"""R393 local scoring of sealed official E080 left reloads. No training. No role pruning."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"R378")]
import check393 as m
import domain393 as area
import ballot
sys.path.insert(0,str(m.SRC))
import archive80 as ar
import score378 as old

need, count = m.need, m.n


def preflight(sel,run):
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=m.ROOT).decode().strip()
    paths=[HERE/k for k in ("PLAN.md","BOUNDARY.md","RULING.md","PREFLIGHT.md","check393.py",
                            "ballot.py","domain393.py","chain.json","ballot.json","domain.json",
                            "score393.py","test393.py","peer.py")]+[Path(ar.__file__)]
    files=[p.relative_to(m.ROOT).as_posix() for p in paths]
    git("ls-files","--error-unmatch","--",*files)
    need(not git("status","--porcelain","--",*files),"uncommitted preflight")
    _,r,p=m.verify(sel,run)
    ar.preflight()
    need(not r["stopped"] and tuple(r["mapping"][j] for j in ar.TRAIN)==m.JOBS==ar.TRAIN,
         "full batch required")
    need(area.certificate(sel,run)==m.load(HERE/"domain.json"),"start census")
    control=m.load(m.REC/"E077/predictions.json")
    need(p["files"]["keep/init_view.npz"]==control["files"]["keep/init_view.npz"],"keep identity")
    return p["files"]


def predecessor(a):
    return m.origin(a.split("_",1)[1]) if a.startswith("b") and a!="base" else a


def any_hit(mask,ix):
    return np.logical_or.reduce([mask.ravel()[j] for j in ix])


def kernel_evidence(sel,run,fp,panels):
    index={}
    for band,panel in panels.items():
        for key,ix in old.support(panel).items():
            if key not in ar.SCOPES:
                continue
            tapped=np.zeros(panel.z.size,bool)
            for i in ix:
                tapped[i]=True
            index[band,key]=(ix,tapped)
    c=m.load(run/"predictions.json")["config"]["camera"]
    for a in ar.INITIAL:
        state=m.read(run/"cpu"/a/"state.npz")
        count_new=len(state["id"])-m.N
        counter=m.load(sel/a/"counterfactual.json")["retint"]
        w=m.read(run/a/"init_weights.npz","direct","share","near","train")
        pixels=[]
        if count_new:
            lens=area.optics(c,{k:state[k][m.N:] for k in ("xyz","scale","quat")})
            for i in range(count_new):
                values=area.stencil(lens,i)[0]
                pixels.append(values[values<ballot.SIZE])
        for (band,key),(ix,mask) in index.items():
            active=np.array([mask[idx].any() for idx in pixels],bool)
            report=dict(n=len(ix[0]),hits=count(any_hit(fp[a],ix)),added=count_new,touch=count(active),
                        positive=count(active & (w["direct"]>0).all(1)),
                        training=count(active & (w["train"]>0).all(1)),
                        strong=count(active & (w["share"]>=.5).all(1)),
                        no_near=count(active & ~w["near"]),
                        retint=count(active & np.array([v["explains"] for v in counter],bool)))
            yield old.row("kernels",a,band,key,report)


def reach(a,b,ref,ix,x,y,truth,px,py,v,w,fa,fb,key):
    aa,bb=any_hit(fa,ix),any_hit(fb,ix)
    only_a,only_b,common=aa&~bb,bb&~aa,aa&bb
    inside=aa|bb
    both=np.isfinite(x)&np.isfinite(y)
    adds=np.isfinite(x)&~np.isfinite(y)
    losses=~np.isfinite(x)&np.isfinite(y)
    observed=area.impact(v,w)
    changed=any_hit(observed["changed"],ix)&both
    large=any_hit(observed["large"],ix)&both
    ans=abs(x-truth)
    ctl=abs(y-truth)
    costs=np.where(np.isfinite(ctl),np.minimum(ctl,1.),1.)-np.where(np.isfinite(ans),np.minimum(ans,1.),1.)
    def budget(m):
        return float(np.where(m,costs,0.).sum()*1000/len(costs)) if len(costs) else 0.
    def mae(err,cap):
        z=err[inside]
        if cap:
            z=np.where(np.isfinite(z),np.minimum(z,1.),1.)
        return old.r.mean(z,1000.) if np.isfinite(z).all() else None
    diff=(ctl-ans)*1000.
    out=dict(n=len(x),union=count(inside),only_a=count(only_a),only_b=count(only_b),overlap=count(common),
             both_full=count(both),changed=count(changed),large=count(large),add_full=count(adds),
             loss_full=count(losses),alpha_only=count(any_hit(observed["alpha_only"],ix)&both&~changed),
             inside_changed=count(changed&inside),inside_large=count(large&inside),
             diff_a=count(changed&only_a),diff_b=count(changed&only_b),diff_ab=count(changed&common),
             common=count(both&inside),add=count(adds&inside),lost=count(losses&inside),
             neither=count(inside&~(both|adds|losses)),better=count(both&inside&(diff>ar.EPS)),
             worse=count(both&inside&(diff < -ar.EPS)),tie=count(both&inside&(abs(diff)<=ar.EPS)),
             new=count(inside&np.isfinite(ans)&(ans>1.)&((ctl<=1.)|adds)),
             fixed=count(inside&both&(ans<=1.)&(ctl>1.)),
             gt_a=count(inside&np.isfinite(ans)&(ans>1.)),gt_b=count(inside&np.isfinite(ctl)&(ctl>1.)),
             mae_a=mae(ans,False),mae_b=mae(ctl,False),cap_a=mae(ans,True),cap_b=mae(ctl,True),
             part_gain_mm=budget(inside),other_gain_mm=budget(~inside),
             only_a_mm=budget(only_a),only_b_mm=budget(only_b),overlap_mm=budget(common),
             shared_gain_mm=old.r.mean(diff[both&inside]),edge_reversal=0)
    if px is not None:
        ha,hb=(ans<=1.)&(abs(px)<=1.),(ctl<=1.)&(abs(py)<=1.)
        out.update(earned=count(inside&ha&~hb),broken=count(inside&hb&~ha))
    if key=="edge_fine":
        out.update(reversals(a,b,ref,x[inside],y[inside],truth[inside],tuple(j[inside] for j in ix)))
    return out

def frame(run, sig, role, half):
    path = ("base_view.npz" if role=="base" else role+"/init_view.npz" if role in ar.INITIAL
            else role+"/final_view.npz")
    v = old.c.checked_arrays(run/path, sig[path], ("z","alpha"))
    return old.disparity(v["z"].astype(float),v["alpha"].astype(float),half)


def reversals(a, b, ref, y, x, target, ix):
    # a,b,ref in m and y,x their signed differences, based on endpoint pairs.
    change = (abs(b-ref)-abs(a-ref)).ravel()*1000
    both = np.isfinite(change[ix[0]]) & np.isfinite(change[ix[1]])
    minimum = np.minimum(change[ix[0]], change[ix[1]])
    ok = both & (minimum >= -ar.EPS)
    harm = (abs(y-target)-abs(x-target))*1000 > ar.EPS
    return dict(points_not_worse=count(ok), edge_reversal=count(ok & harm),
                edge_reversal_exact=count(both & (minimum >= 0) & harm),
                both_better_harm=count(both & (minimum > ar.EPS) & harm))


def batch(panel, maps, new, pairs, band, half, initial, views, fp):
    masks = old.support(panel)
    z = {a:panel.read(d)[1] for a,d in maps.items()}
    full = {} if half else {a:panel.score(maps[a]) for a in new}
    for key in ar.PRIMARY if half else ar.GROUPS:
        ix = masks[key]
        truth = old.sample(panel.z,ix)
        values = {a:old.sample(v,ix) for a,v in z.items()}
        px = {a:d.ravel()[ix[0]]-panel.d.ravel()[ix[0]] for a,d in maps.items()} if len(ix)==1 else {}
        for a in new:
            out = old.single(values[a], truth, px.get(a))
            if not half:
                independent = old.component(full[a], key)
                need(all(independent[k]==out[k] for k in ("n","missing","answered")), "R359 support")
                if out["n"]:
                    need(abs(independent["capped_mm"]-out["capped_mm"]) < ar.EPS, "R359 cost")
                for k in ("signed_scale","residual_rms_mm","ref_rms_mm","sign_resolved"):
                    if k in independent:
                        out[k] = independent[k]
            yield old.row("half" if half else "score", a, band, key, out)
        if half:
            continue
        if key in ar.SCOPES:
            for a,b in pairs:
                if (a,b) in ar.IMPACTS:
                    info=reach(z[a],z[b],panel.z,ix,values[a],values[b],truth,px.get(a),px.get(b),
                               views[a],views[b],fp["guard"],fp[predecessor(b)],key)
                    yield old.row("reach",a,band,key,info,b)
        if len(ix)==3:
            flat = np.zeros_like(truth)
            if initial:
                yield old.row("score","zero",band,key,old.single(flat,truth))
            if key=="relief":
                for a in new:
                    yield old.row("pair", a, band, key, old.pair(values[a],flat,truth), "zero")
        if key in ar.PRIMARY or (key in ar.DIRS and band=="pooled"):
            for a,b in pairs:
                out = old.pair(values[a], values[b], truth, px.get(a), px.get(b))
                if key=="edge_fine":
                    out.update(reversals(z[a],z[b],panel.z,values[a],values[b],truth,ix))
                yield old.row("pair",a,band,key,out,b)


def closure(rows):
    old.closure(rows)
    home=m.REC/"E077"
    meta=m.load(home/"manifest.json")
    label={"keep":"keep","base":"base","legacy":"legacy","zero":"flat"}
    previous={}
    for band in ar.BANDS:
        path=m.REV/"R385"/("raw_"+band+".csv")
        need(m.sha(path)==meta["inputs"][path.relative_to(m.ROOT).as_posix()],"prior table")
        for row in ar.parse(path.read_bytes()):
            previous[tuple(row[k] for k in ar.ID)]=row
    checked=0
    for row in rows:
        if row["kind"] not in ("score","half") or row["method"] not in label:
            continue
        x={**row,"method":label[row["method"]]}
        y=previous[tuple(x[k] for k in ar.ID)]
        need(x.keys()==y.keys() and all(abs(v-y[k])<=ar.EPS for k,v in x.items() if k not in ar.ID),
             "old control mismatch")
        checked+=1
    need(checked==sum(k in ("score","half") and a in label for k,a,_,_,_ in ar.keyset()),"closure")
    print("E073 336 values. E077",checked,"rows verified.")


def measure(run, previous, polar):
    h=preflight(previous,run)
    fp=area.masks(run)
    scene=old.reader.load_scene(polar)
    panels={tag:old.panels(scene,tag) for tag in ar.BANDS}
    need(all(m.eq(scene.windows[k],v) for k,v in area.bands().items()),"band definition")
    rows=list(kernel_evidence(previous,run,fp,panels))
    initial = ar.INITIAL+("base","legacy")
    groups = [initial]+[tuple(ar.block(i,x) for x in ar.TRAIN) for i in ar.BLOCKS]
    for half in (False, True):
        for n, names in enumerate(groups):
            new = tuple(a for a in names if not (half and a=="legacy"))
            pairs = [] if half else [(a,b) for a,b in ar.PAIRS if a in new]
            used = tuple(dict.fromkeys((*new, *(b for a,b in pairs))))
            maps = {a:scene.original if a=="legacy" else frame(run,h,a,half) for a in used}
            views={a:area.view(run,a) for a in used if a not in ("base","legacy")} if not half else {}
            for band in ar.BANDS:
                rows.extend(batch(panels[band],maps,new,pairs,band,half,n==0,views,fp))
            print("half" if half else "official", n, len(new), "complete", flush=True)
            del maps,views
    closure(rows)
    ar.summary([r for r in rows if r["kind"] not in ("reach","kernels")],
               [r for r in rows if r["kind"]=="reach"])
    need(m.verify(previous,run)[2]["files"]==h,"source drift")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("selection", "run", "polar"):
        p.add_argument(k, type=Path)
    p.add_argument("--save",action="store_true")
    a = p.parse_args()
    targets = {s:HERE/("raw_"+s+".csv") for s in ar.SHEETS}
    if a.save:
        need(not any(f.exists() for f in targets.values()), "existing output")
    tables = ar.sheets(measure(a.run,a.selection,a.polar))
    for s, data in tables.items():
        if a.save:
            with targets[s].open("xb") as f:
                f.write(data)
        else:
            need(targets[s].read_bytes()==data, "reproduction "+s)
    ar.assemble()
    print("All signed-scan summaries matched." if not a.save else "All tables sealed.")


if __name__=="__main__":
    main()
