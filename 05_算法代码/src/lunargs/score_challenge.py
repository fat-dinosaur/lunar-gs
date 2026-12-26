"""E003 evaluation in independent seed blocks. Own and pair-specific support."""
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from . import challenge
from .records import write_result

WORLDS = ("P","M","F")
CONTRASTS = ("loss_m","pit_m","mimic_m","flat_m","paint_m")
COLUMNS = ("case","kind","condition","texture","diameter_m","method","baseline","status",
           "n","n_floor","total_floor","n_rim","total_rim","coverage","support_digest",
           "image_digest","height_digest","truth_m","depth_m","bias_m","mae_m",
           "base_loss_m","candidate_loss_m",*CONTRASTS)


def support(cfg, scene, fields):
    n, m = scene.n, cfg["margin_px"]
    area = np.zeros((n,n),bool)
    if m<1 or n<=2*m:
        raise ValueError("invalid reporting region")
    area[m:-m,m:-m] = True
    valid = area.copy()
    for z in fields:
        if z.shape!=area.shape:
            raise ValueError("unexpected shape")
        valid &= np.isfinite(z)
    rim, floor = scene.regions()
    if ((rim|floor)&~area).any() or (rim&floor).any() or not (rim.any() and floor.any()):
        raise ValueError("invalid pit location")
    reason, counts = [],{}
    for name, zone in [("floor",floor),("rim",rim)]:
        have, want = int((valid&zone).sum()),int(zone.sum())
        counts["n_"+name],counts["total_"+name] = have,want
        if have < cfg["require_region_fraction"]*want:
            reason.append(name)
    return valid, dict(n=int(valid.sum()), coverage=float(valid.sum()/area.sum()),
                       support_digest=challenge.sha(valid), **counts,
                       status="_".join(reason) if reason else "ok")


def own(cfg, key, scene, fields, status, img_digest):
    condition,seed,d,world = key
    truth = scene.ground(world)
    for method in cfg["methods"]:
        z = fields[method]
        mask, info = support(cfg,scene,[z])
        if status[method]!="ok":
            info["status"] = status[method]
        if info["n"]:
            error = z[mask]-truth[mask]
            info.update(bias_m=float(error.mean()), mae_m=float(np.abs(error).mean()))
        if info["status"]=="ok":
            for name, a in [("truth_m",truth), ("depth_m",z)]:
                info[name] = scene.measure(np.where(mask,a,np.nan),cfg["require_region_fraction"])
        yield dict.fromkeys(COLUMNS) | dict(case=challenge.tag(key)+"_"+method,
            condition=condition, texture=seed, diameter_m=d, kind=world,method=method,
            image_digest=img_digest,height_digest=challenge.sha(z),**info)


def paired(cfg, key, scene, estimates, base, cand):
    """Other methods can be entirely absent with no effect on this contrast."""
    condition,seed,d = key
    method_keys = [(w,m) for w in WORLDS for m in (base,cand)]
    both = [estimates[w][m] for w,m in method_keys]
    valid, info = support(cfg,scene,both)
    if info["status"]=="ok":
        measure = lambda z: scene.measure(np.where(valid,z,np.nan),cfg["require_region_fraction"])
        ref = {w:measure(scene.ground(w)) for w in WORLDS}
        def risk(method):
            p,m,f = (measure(estimates[w][method])-ref[w] for w in WORLDS)
            return np.abs([p-m, p, m, f, m-f])
        a,b = risk(base), risk(cand)
        info.update(dict(zip(CONTRASTS,(b-a).tolist())))
        info.update(base_loss_m=float(a[0]),candidate_loss_m=float(b[0]))
    return dict.fromkeys(COLUMNS) | dict(case=challenge.tag(key)+"_vs_"+base+"_"+cand,
        condition=condition,texture=seed,diameter_m=d,kind="pair",method=cand,
        baseline=base, **info)


def rows_for(cfg, cases):
    """Check that the data stream is complete before scoring each triplet."""
    prefix = lambda item:item[0][:3]
    for key, batch in groupby(cases,key=prefix):
        estimates = {}
        for fullkey, scene, fields, status, img_digest, _ in batch:
            world = fullkey[3]
            if world in estimates or set(fields)!=set(cfg["methods"]):
                raise ValueError("duplicate world or method set mismatch")
            if scene.seed!=key[1] or scene.diameter_m!=key[2]:
                raise ValueError("reference identity mismatch")
            estimates[world] = fields
            yield from own(cfg,fullkey,scene,fields,status,img_digest)
        if set(estimates)!=set(WORLDS):
            raise ValueError("missing member of paired intervention")
        for base,candidate in cfg["checks"]:
            yield paired(cfg,key,scene,estimates,base,candidate)


def boot(values, spec):
    if not values:
        return None
    rng = np.random.default_rng(spec["bootstrap_seed"])
    x = np.asarray(values,float)
    out = dict(n=len(x),mean=float(x.mean()),low=None,high=None)
    if len(x)>1:
        resamples = rng.integers(0,len(x),size=(spec["bootstrap_draws"],len(x)))
        out["low"], out["high"] = np.quantile(x[resamples].mean(axis=1),[.025,.975]).tolist()
    return out


def decision(spec, complete, planned):
    """One success per required block. Missing blocks deliberately cannot win."""
    if planned<1 or len(complete)>planned:
        raise ValueError("block denominator mismatch")
    wins = sum(1 for b in complete if b["loss_m"]<=-spec["required_mean_gain_m"] and
               max(b[k] for k in ("pit_m","mimic_m","flat_m"))<=spec["max_added_error_m"])
    res = binomtest(wins, planned, spec["null_rate"], alternative="greater")
    low = res.proportion_ci(confidence_level=1-spec["alpha"], method="exact").low
    return dict(planned=planned, complete=len(complete), wins=wins, rate=wins/planned,
                p_one_sided=float(res.pvalue),low_one_sided=float(low),
                passed=bool(res.pvalue<=spec["alpha"]))


def summarize(cfg, rows, split):
    plan = challenge.plan(cfg,split)
    groups = {k[:3] for k in plan}
    own_expected = {k+(m,None) for k in plan for m in cfg["methods"]}
    contrasts = {k+("pair",b,a) for k in groups for a,b in cfg["checks"]}
    data = {}
    for row in rows:
        k = tuple(row[f] for f in ("condition","texture","diameter_m","kind","method","baseline"))
        if k in data:
            raise ValueError("duplicate measurement")
        data[k] = row
    if data.keys()!=own_expected|contrasts:
        raise ValueError("missing or unexpected rows")
    spec = cfg["primary"]
    result = dict(n_inputs=len(plan),n_rows=len(rows),split=split,conditions={})
    def avg(seq):
        vs = [v for v in seq if v is not None]
        return float(np.mean(vs)) if vs else None
    for c in cfg["conditions"]:
        name = c["key"]
        seeds = sorted({k[1] for k in groups if k[0]==name})
        summary = dict(seeds=len(seeds),methods={},pairs={})
        result["conditions"][name] = summary
        for m in cfg["methods"]:
            values = summary["methods"][m]={}
            for w in WORLDS:
                group = [data[k+(m,None)] for k in plan if k[0]==name and k[3]==w]
                ok = [r for r in group if r["status"]=="ok"]
                values[w] = dict(n=len(group),measured=len(ok),
                    coverage=avg(r["coverage"] for r in group),mae_m=avg(r["mae_m"] for r in group),
                    bias_m=avg(r["bias_m"] for r in group),
                    depth_ae_m=avg(abs(r["depth_m"]-r["truth_m"]) for r in ok),
                    depth_m=avg(r["depth_m"] for r in ok),truth_m=avg(r["truth_m"] for r in ok))
        for base,cand in cfg["checks"]:
            complete = []
            dropped = []
            for s in seeds:
                rr = [data[name,s,d,"pair",cand,base] for d in c["diameters"]]
                if all(r["status"]=="ok" for r in rr):
                    complete.append({k:avg(r[k] for r in rr)
                       for k in (*CONTRASTS,"base_loss_m","candidate_loss_m")})
                else:
                    dropped.append(s)
            summary["pairs"][base+"_to_"+cand] = dict(planned=len(seeds),complete=len(complete),
                dropped=dropped, base_loss_m=avg(r["base_loss_m"] for r in complete),
                candidate_loss_m=avg(r["candidate_loss_m"] for r in complete),
                change={k:boot([r[k] for r in complete],spec) for k in CONTRASTS})
            if name=="main" and (base,cand)==(spec["baseline"],spec["candidate"]):
                result["decision"] = decision(spec,complete,len(seeds))
    if "decision" not in result:
        raise ValueError("preregistered pair is missing")
    return result


def run(cfg, out, *, split="evaluation"):
    elapsed = []
    def run_cases():
        for item in challenge.groups(cfg,Path(out)/"cache",split=split):
            elapsed.append(item[-1])
            yield item
    rows = list(rows_for(cfg,run_cases()))
    summary = summarize(cfg,rows,split)
    extra = dict(**challenge.versions(), input_signature=challenge.signature(cfg),
                 sum_fit_seconds=round(sum(elapsed),3),split=split)
    write_result(cfg,rows,summary,out,challenge.MODULES+["score_challenge.py"],extra=extra)
    return rows, summary
