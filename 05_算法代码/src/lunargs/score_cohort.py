"""E006. Measure the six protected errors on one fixed region, analyse by terrain."""
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from . import cohort, terrain
from .records import write_result

WORLDS = "PMF"
PARTS = ("P","M","F","PM","PF","MF")


def losses(e):
    """Absolute errors against zero and each other. R is their maximum."""
    p,m,f = e
    a = np.asarray([p,m,f,p-m,p-f,m-f],float)
    if not np.isfinite(a).all():
        raise ValueError("missing error component")
    return np.abs(a)


def scan(cfg, job, estimates):
    n,margin = cfg["n"],cfg["margin_px"]
    area = np.zeros((n,n),bool)
    area[margin:-margin,margin:-margin] = True
    ids = {k:i for i,k in enumerate(cohort.indices(cfg))}
    st = cfg["stereo"]
    for d in cfg["diameter_m"]:
        scene = terrain.Terrain.make(job.seed,d,n=n,gsd_m=cfg["gsd_m"])
        rim,floor = scene.regions()
        if ((rim|floor)&~area).any() or (rim&floor).any() or not rim.any() or not floor.any():
            raise ValueError("invalid target")
        truth = {w:scene.ground(w) for w in WORLDS}
        if not np.array_equal(truth["M"],truth["F"]):
            raise ValueError("broken counterfactual")
        reference = {w:float(scene.measure(z,1.)) for w,z in truth.items()}
        for light in cfg["lights"]:
            for method in cfg["methods"]:
                row = dict(case=f"{job.key}_{d}_{light[0]}_{method}",seed=job.seed,
                           half_angle_deg=job.angle,diameter_m=d,light=light,method=method,
                           ref_P=reference["P"],ref_M=reference["M"])
                bad = ""
                for w in WORLDS:
                    z = estimates[method][ids[d,light,w]]
                    valid = np.isfinite(z)&(z>=st["min_m"])&(z<=st["max_m"])&area
                    distance = np.minimum(z-st["min_m"],st["max_m"]-z)
                    row["n_"+w] = int(valid.sum())
                    row["edge_"+w] = int((valid & (distance<=st["step_m"]/2+1e-8)).sum())
                    ok = np.array_equal(area,valid)
                    if not ok:
                        bad += w
                    row["e_"+w] = float(scene.measure(z,1.)-reference[w]) if ok else None
                    row["mae_"+w] = float(np.abs(z[area]-truth[w][area]).mean()) if ok else None
                row["status"] = bad or "ok"
                row["R"] = float(errors(row).max()) if not bad else None
                yield row


def errors(row):
    return losses([row["e_"+w] for w in WORLDS])


def describe(values):
    v = [x for x in values if x is not None]
    if not v:
        return dict(n=0,mean=None,median=None,p90=None,maximum=None)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite observation")
    return dict(n=len(v),mean=float(np.mean(v)),median=float(np.median(v)),
                p90=float(np.quantile(v,.9)),maximum=float(np.max(v)))


def describe_cells(cells,cap):
    ok = [r for r in cells if r["status"]=="ok"]
    result = dict(planned=len(cells),complete=len(ok),R=describe(r["R"] for r in ok),
                  over_1m=sum(r["R"]>1. for r in ok),capped_R=describe(
        min(r["R"],cap) if r["status"]=="ok" else cap for r in cells))
    for w in WORLDS:
        result["signed_"+w] = describe(r["e_"+w] for r in cells)
        result["grid_"+w] = describe(r["mae_"+w] for r in cells)
        result["finite_"+w] = sum(r["n_"+w] for r in cells)
        result["endpoint_"+w] = sum(r["edge_"+w] for r in cells)
    result["absolute"] = {k:describe(errors(r)[i] for r in ok) for i,k in enumerate(PARTS)}
    return result


def assess(spec,baseline,candidate,threshold):
    """One success only if every guard holds on the same terrain block."""
    if len(baseline)!=8 or len(candidate)!=8:
        raise ValueError("eight conditions required")
    def value(row):
        cap = spec["failure_cap_m"]
        return cap if row["R"] is None else min(row["R"],cap)
    pairs = list(zip(baseline,candidate,strict=True))
    change = float(np.mean([value(b)-value(a) for a,b in pairs]))
    if any(r["status"]!="ok" for r in baseline+candidate):
        return dict(complete=False,win=False,capped=change)
    parts = np.stack([errors(b)-errors(a) for a,b in pairs]).mean(axis=0)
    delta = np.array([b["R"]-a["R"] for a,b in pairs])
    masks = dict(gain=bool(delta.mean()<=-threshold),
                 protected=bool(parts.max()<=spec["max_added_component_m"]),
                 cell=bool(delta.max()<=spec["max_added_cell_m"]))
    return dict(complete=True, win=all(masks.values()),capped=change,
                delta=float(delta.mean()),parts=parts,**masks)


def holm(pvalues, alpha):
    """Step-down procedure. Adjusted p-values are cumulative maxima."""
    out = {}
    previous = 0.
    for i,(name,p) in enumerate(sorted(pvalues.items(),key=lambda x:(x[1],x[0]))):
        if not 0<=p<=1:
            raise ValueError("p-value out of range")
        previous = max(previous,min(1.,(len(pvalues)-i)*p))
        out[name] = dict(adjusted_p=previous, passed=bool(previous<=alpha))
    return out


def bootstrap(delta, spec):
    # Seed clustering is handled before this step. Never resample pixels or views.
    if len(delta)<2:
        return dict(n=len(delta),mean=delta[0] if delta else None,low=None,high=None)
    rng = np.random.default_rng(spec["bootstrap_seed"])
    n = len(delta)
    indices = rng.integers(n,size=(spec["bootstrap_draws"],n))
    low,high = np.quantile(np.asarray(delta)[indices].mean(axis=1),[.025,.975])
    return dict(n=n,mean=float(np.mean(delta)),low=float(low),high=float(high))


def compare(cfg,index,seeds,cells,base,margin):
    spec = cfg["primary"]
    results = {}
    for s in seeds:
        def block(method):
            return [index[s,*cell,method] for cell in cells]
        results[s] = assess(spec,block(base),block(spec["candidate"]),margin)
    ok = [r for r in results.values() if r["complete"]]
    wins = sum(r["win"] for r in results.values())
    p = binomtest(wins,len(seeds),spec["null_rate"],alternative="greater")
    return dict(planned=len(seeds),complete=len(ok),wins=wins,p=float(p.pvalue),
                incomplete=[s for s,r in results.items() if not r["complete"]],
                pass_gain=sum(r["gain"] for r in ok),pass_components=sum(r["protected"] for r in ok),
                pass_cell=sum(r["cell"] for r in ok),
                R_change_m=bootstrap([r["delta"] for r in ok],spec),
                capped_change_m=bootstrap([r["capped"] for r in results.values()],spec),
                components={k:describe(float(r["parts"][i]) for r in ok) for i,k in enumerate(PARTS)})


def summarize(cfg,rows,split):
    jobs = cohort.plan(cfg,split)
    seeds = sorted({j.seed for j in jobs})
    cells = [(a,d,l) for a in cfg["half_angles_deg"] for d in cfg["diameter_m"] for l in cfg["lights"]]
    index = {(r["seed"],r["half_angle_deg"],r["diameter_m"],r["light"],r["method"]):r
             for r in rows}
    if (len(index)!=len(rows) or len({r["case"] for r in rows})!=len(rows) or
            set(index)!={(s,*cell,m) for s in seeds for cell in cells for m in cfg["methods"]}):
        raise ValueError("cells changed")
    spec = cfg["primary"]
    methods = {}
    strata = defaultdict(dict)
    for m in cfg["methods"]:
        methods[m] = describe_cells([index[s,*c,m] for s in seeds for c in cells],spec["failure_cap_m"])
        for c in cells:
            name = "a%d_d%d_%s" % c
            strata[name][m] = describe_cells([index[s,*c,m] for s in seeds],spec["failure_cap_m"])
    family = {b:compare(cfg,index,seeds,cells,b,t) for b,t in spec["family_m"].items()}
    adjustment = holm({b:r["p"] for b,r in family.items()},spec["alpha"])
    for b,r in family.items():
        r.update(adjustment[b])
    return dict(split=split,n_blocks=len(seeds),n_inputs=3*len(seeds)*len(cells),
                n_rows=len(rows),methods=methods,strata=dict(strata),comparisons=family,
                passed_all=all(r["passed"] for r in family.values()))


def run(cfg,out,split="evaluation"):
    jobs,registry,extra = cohort.sealed(cfg,out,split)
    rows = []
    for job,fields in cohort.cases(cfg,out,jobs,registry):
        rows.extend(scan(cfg,job,fields))
    summary = summarize(cfg,rows,split)
    write_result(cfg,rows,summary,out,cohort.SOURCES+["score_cohort.py"],extra=extra)
    return rows,summary
