"""Evaluate the locked E076 GPU reloads on CPU. No renderer or training imports."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import check378 as c
sys.path[:0]=[str(c.ROOT/"05_算法代码/ellipsoid_gs"), str(c.REV/"R333"), str(c.REV/"R359")]
import archive76 as ar
import score333 as reader
import geometry333 as geometry
import score359 as r

need=ar.need
n=r.count


def official(run, hashes, method):
    """No path substitution for missing phases. Native views and kernel centres are excluded."""
    if method=="base":
        key="base_view.npz"
    else:
        arm,stage=method.split("_")
        need(arm in ar.ARMS and stage in ar.STAGES,"only official readouts")
        key=arm+"/"+stage+"_view.npz"
    frame=c.checked_arrays(run/key,hashes[key],("z","alpha"))
    return frame["z"].astype(float),frame["alpha"].astype(float)


def disparity(z,alpha,half=False):
    d,good=geometry.validity(z,alpha)
    v=good["half" if half else "positive"]
    return np.where(v,d,np.nan)


def panels(scene, band):
    p=r.Panel(q=scene.q,terrain=scene.tt,roi=scene.windows[band],ref_z_m=scene.z,ref_d_px=scene.d,
              old_d_px=scene.original,fb_px_m=scene.fb,pooled_e073=band=="pooled")
    for k,m in scene.domains(scene.windows[band]).items():
        need(np.array_equal(p.masks[k],m),"R333 "+k)
    need(np.array_equal(p.masks["fine"],p.masks["tt"]&scene.fine),"fine")
    return p


def support(p):
    groups={k:(np.flatnonzero(m),) for k,m in p.masks.items()}
    for k in ("main","fine","tt","outside"):
        m=p.masks[k]
        y,x=np.nonzero(m[:,:-4]&m[:,4:])
        i=y*m.shape[1]+x
        groups["edge_"+k]=(i,i+4)
    for k,spec in r.STENCILS.items():
        groups["h_"+k]=r.indices(p.masks["tt"],spec)
    groups["relief"]=tuple(np.concatenate([groups[k][j] for k in ar.DIRS]) for j in range(3))
    need(set(groups)==set(ar.GROUPS),"domains")
    return groups


def sample(z,ix):
    x=z.ravel()
    if len(ix)==1:
        return x[ix[0]]
    if len(ix)==2:
        return x[ix[1]]-x[ix[0]]
    return r.contrast(z,ix)


def single(y,ref,dp=None):
    err=y-ref
    e=abs(err)
    row=r.summary(e)
    good=np.isfinite(e)
    if good.any():
        a=e[good]
        p95,p99=np.quantile(a,[.95,.99])
        row.update(bias_mm=r.mean(err[good],1000.),max_mm=float(a.max()*1000),
                   conditional_p95_mm=float(p95*1000),p99_mm=float(p99*1000))
    if dp is not None:
        row.update(near_gt1m=n(err < -1.),far_gt1m=n(err > 1.),
                   fine_hits=n((e<=1.)&(abs(dp)<=1.)),gt4px=n(good&(abs(dp)>4.)))
    return row


def pair(a,b,target,da=None,db=None):
    """Positive gain favours a. Counts and totals preserve all four support cells."""
    x,y=abs(a-target),abs(b-target)
    fa,fb=np.isfinite(x),np.isfinite(y)
    both,add,lost=fa&fb,fa&~fb,~fa&fb
    cap=np.where(fb,np.minimum(1.,y),1.)-np.where(fa,np.minimum(1.,x),1.)
    diff=(y[both]-x[both])*1000.
    def part(mask):
        return r.mean(np.where(mask,cap,0.),1000.)
    out=dict(n=int(x.size),both=n(both),added=n(add),lost=n(lost),neither=n(~fa&~fb),
             introduced_gt1m=n(both&(x>1.)&(y<=1.)),fixed_gt1m=n(both&(y>1.)&(x<=1.)),
             new_gt1m=n(add&(x>1.)),lost_gt1m=n(lost&(y>1.)),gain_mm=r.mean(cap,1000.),
             paired_gain_mm=part(both),added_gain_mm=part(add),lost_gain_mm=part(lost),
             shared_a_mm=r.mean(x[both],1000.), shared_b_mm=r.mean(y[both],1000.),
             raw_shared_gain_mm=r.mean(diff),better=n(diff>ar.EPS),worse=n(diff < -ar.EPS),
             tie=n(abs(diff)<=ar.EPS), worst_change_mm=float(-diff.min()) if diff.size else None,
             best_change_mm=float(diff.max()) if diff.size else None)
    if da is not None:
        hit_a=(x<=1.)&(abs(da)<=1.)
        hit_b=(y<=1.)&(abs(db)<=1.)
        out.update(gained_fine=n(both&hit_a&~hit_b),lost_fine=n(both&~hit_a&hit_b))
    return out


def component(row, name):
    if name=="relief" or name.startswith("h_"):
        return row["detail_vs_flat"]["pooled" if name=="relief" else name[2:]]
    if name.startswith("edge_"):
        return row["x4"][name[5:]]
    return row[name]


def row(kind,method,band,scope,values,other="all"):
    return dict(kind=kind,method=method,band=band,scope=scope,part=other,
                **{k:v for k,v in values.items() if v is not None})


def collect(p,maps,band):
    """Map names never select a different denominator. Each template is evaluated once."""
    rows=[]
    masks=support(p)
    has_half="legacy" not in maps
    groups=ar.PRIMARY if has_half else ar.GROUPS
    z={a:p.read(d)[1] for a,d in maps.items()}
    scores={} if has_half else {a:p.score(d) for a,d in maps.items()}
    for key in groups:
        ix=masks[key]
        truth=sample(p.z,ix)
        vals={a:sample(v,ix) for a,v in z.items()}
        px={a:d.ravel()[ix[0]]-p.d.ravel()[ix[0]] for a,d in maps.items()} if len(ix)==1 else {}
        for name,value in vals.items():
            fields=single(value,truth,px.get(name))
            if not has_half:
                b=component(scores[name],key)
                need(all(b[k]==fields[k] for k in ("n","missing","answered")),"R359 n")
                if fields["n"]:
                    need(abs(b["capped_mm"]-fields["capped_mm"])<ar.EPS,"R359 cap")
                for k in ("signed_scale","residual_rms_mm","ref_rms_mm","sign_resolved"):
                    if k in b:
                        fields[k]=b[k]
            rows.append(row("half" if has_half else "score",name,band,key,fields))
        if has_half:
            continue
        if len(ix)==3:
            flat=np.zeros_like(truth)
            rows.append(row("score","flat",band,key,single(flat,truth)))
            if key=="relief":
                for name,value in vals.items():
                    rows.append(row("pair",name,band,key,pair(value,flat,truth),"flat"))
        if key in ar.PRIMARY or (band=="pooled" and key in ar.DIRS):
            for a,b in ar.PAIRS:
                fields=pair(vals[a],vals[b],truth,px.get(a),px.get(b))
                if key=="edge_fine":
                    ea,eb=abs(z[a]-p.z),abs(z[b]-p.z)
                    not_worse=np.isfinite(ea)&np.isfinite(eb)&((ea-eb)*1000<=ar.EPS)
                    both_ok=not_worse.ravel()[ix[0]] & not_worse.ravel()[ix[1]]
                    harm=(abs(vals[a]-truth)-abs(vals[b]-truth))*1000>ar.EPS
                    strict=(ea<=eb).ravel()
                    fields.update(points_not_worse=n(both_ok),edge_reversal=n(both_ok&harm),
                                  edge_reversal_exact=n(strict[ix[0]]&strict[ix[1]]&harm))
                rows.append(row("pair",a,band,key,fields,b))
    return rows


def closure(rows):
    """Compare legacy and original reload to the already disclosed E073 table."""
    old=c.REC/"E073"
    need(c.sha(old/"trials.csv")==c.doc(old/"manifest.json")["outputs"]["trials.csv"],"E073 lock")
    with (old/"trials.csv").open(encoding="utf8",newline="") as f:
        prev={(v["method"],v["support"],v["band"]):v for v in csv.DictReader(f)}
    fields=("n","answered","missing","fail","capped_mm","conditional_mae_mm",
            "complete_mae_mm","conditional_p95_mm")
    mapping=dict(main="main",fine="fine",coarse="coarse",q="q",outside="outside",
                 edge_fine="x4f",edge_main="x4")
    checks=0
    for x in rows:
        if x["kind"]!="score" or x["method"] not in ("legacy","base") or x["scope"] not in mapping:
            continue
        name,mode=("SGBM","original") if x["method"]=="legacy" else ("zer_final","positive")
        y=prev[name,mode,"row"+x["band"]]
        for f in fields:
            a,b=x.get(f),y[mapping[x["scope"]]+"_"+f]
            need((b=="" and a is None) or (b!="" and a is not None and abs(float(b)-a)<=ar.EPS),
                 "E073 closure "+name+" "+x["scope"]+" "+f)
            checks+=1
    need(checks==336,"closure coverage")


def evaluate(run,polar):
    # Reference access is downstream of the committed preflight and a fresh integrity audit.
    receipt=ar.doc(HERE/"preflight.json")
    need(receipt==c.verify(run,polar),"preflight")
    h=c.doc(c.HOME/"predictions.json")["files"]
    views={a:official(run,h,a) for a in ar.METHODS if a!="legacy"}
    scene=reader.load_scene(polar)
    rows=[]
    for support_type in ("positive","half"):
        maps={a:disparity(z,alp,support_type=="half") for a,(z,alp) in views.items()}
        if support_type=="positive":
            maps["legacy"]=scene.original
        for band in ar.BANDS:
            rows.extend(collect(panels(scene,band),maps,band))
    closure(rows)
    need(c.verify_inventory(run.resolve())["files"]==h,"input changed")
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--polar",type=Path,required=True)
    opt=parser.parse_args()
    ar.archive(evaluate(opt.run,opt.polar))
    print("E076 tables sealed")
