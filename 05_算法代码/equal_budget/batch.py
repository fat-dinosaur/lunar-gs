"""E028. Only the four disclosed development groups or the public E026 replay."""
from bootstrap import HERE, ROOT
import csv
from collections import defaultdict
import hashlib
import json
import sys
import numpy as np
from equal_budget import compare, METHODS, VARIANTS
from equal_budget.bounds import calibration, dictionary
from guarded_detail.operators import need, metrics
from blind_linear_risk import bank
from test_bounds import test

E26 = ROOT/"06_实验与结果"/"replication"/"E026"
FAMILIES = ("smooth","crater","rim","rough")
TRUE_T = {"nominal":0., "middle":.5, "stress":1.}
DEV = bytes(range(32))


def identity_dev():
    path = ROOT/"05_算法代码"/"blind_linear_risk"/"active.csv"
    with path.open(encoding="ascii") as f:
        rows = {(int(r["group"]),r["family"],r["regime"],r["mode"]):r
                for r in csv.DictReader(f)}
    need(len(rows)==128,"development reference")
    def verify(g,scene,method,variant,noise,info,loss,gain,flags):
        if method!="det" or variant!="full":
            return
        r = rows[g,scene["family"],scene["regime"],noise]
        need(r["waves"]==",".join(map(str,info["waves"])) and
             int(r["step"])==info["moved"],"development selection")
        want = [float(r[k]) for k in ("lo","hi","base0","base1","gain0","gain1","lb0","lb1")]
        actual = [*info["interval"],*loss[0],*gain,*info["lb"]]
        w = json.loads(r["weights"])
        need(list(w)==info["names"],"ordering")
        return max(abs(np.r_[actual,info["weights"]]-np.r_[want,list(w.values())]))
    return verify


def evaluate(g,scene,setting,verify,predictor=compare):
    regime = scene["regime"]
    noise = "calibrated" if setting=="calibrated" else regime
    outputs = predictor(scene["y"],noise=noise)
    x = scene["x"]
    ref = outputs["det","full"][1]
    old = np.asarray(ref["upper"])[:,:7]
    base = outputs["det","full"][0]["plane"]
    values = np.stack([base]+[result[0]["update"] for result in outputs.values()])
    losses = metrics(values-x)
    rows = []
    post = scene.get("released",False)
    if post:
        from disclosed import local_scores
        core,shape,strict = local_scores(x,values)
    for i,((key,(images,info)),trial) in enumerate(zip(outputs.items(),losses[1:],strict=True)):
        method,variant = key
        delta = losses[0]-trial
        lb = np.array(info["lb"])
        slack = delta-lb
        useful = bool(np.all((delta>=.01*losses[0])&(delta>1e-8)))
        worse = bool(delta.min()<-1e-10)
        gap = bool(slack.min()<-1e-10)
        moved = info["moved"]
        lo,hi = info["interval"]
        if not moved:
            need(np.array_equal(base,images["update"]) and not lb.any(),"stop")
        else:
            need(lb.min()>.99e-8,"active")
        need(info["wave_delta"]==.008 and info["interval"]==ref["interval"] and
             info["cost"]==ref["cost"] and
             info["waves"]==(ref["waves"] if variant=="full" else []),"allocation")
        upper = np.array(info["upper"])
        if variant=="full":
            need(np.array_equal(upper[:,7],np.array(ref["upper"])[:,7]),"phase fee")
        else:
            need(np.array_equal(np.array(outputs[method,"full"][1]["upper"])[:,:7],
                                upper),"no refund")
        flags = dict(action=int(moved),useful=int(useful),worse=int(worse),gap=int(gap),
                     miss=int(not lo<=TRUE_T[regime]<=hi))
        if post:
            flags.update(central=int(useful and core[i]),shape=int(useful and shape[i]),
                         strict=int(strict[i]),lossy=int(useful and strict[i]))
        error = verify(g,scene,method,variant,noise,info,[losses[0],trial],delta,flags)
        if error is not None:
            need(error<2e-11,("public mismatch",g,scene["family"],regime,error))
        diff = upper[:,:7]-old
        rows.append(dict(group=g,family=scene["family"],regime=regime,setting=setting,
                         method=method,variant=variant,**flags,win=int(delta.min()>1e-8),
                         gain=delta,lb=lb,slack=slack,fee=upper[:,:7],diff=diff,
                         check=None if error is None else float(error)))
    return rows


def summarize(rows):
    def mean(k):
        return np.mean([s[k] for s in rows],axis=0).tolist()
    def agg(k):
        return sum(s[k] for s in rows)
    flags = {k:agg(k) for k in ("action","win","useful","worse","gap","miss")}
    groups = sorted({s["group"] for s in rows})
    failed = sorted({s["group"] for s in rows if s["worse"] or s["gap"]})
    fees = np.array([s["diff"] for s in rows])
    return dict(n=len(rows),**flags,groups=len(groups),failed=failed,
                stop=len(rows)-agg("action"),nonflat_useful=sum(s["useful"] for s in rows
                                                              if s["family"]!="smooth"),
                gain=mean("gain"),lb=mean("lb"),slack=mean("slack"),
                min_slack=float(np.min([s["slack"] for s in rows])),
                mean_fee=np.mean(mean("fee"),axis=1).tolist(),
                mean_diff=np.mean(fees,axis=(0,2)).tolist(),
                cheaper=int(np.sum(fees< -1e-12)),dearer=int(np.sum(fees>1e-12)))


def assemble(rows,batch,n_methods=len(METHODS)):
    blocks = defaultdict(list)
    for s in rows:
        blocks[s["setting"],s["regime"],s["method"],s["variant"]].append(s)
    result = {}
    count = 4 if batch=="dev" else 64
    need(len(blocks)==n_methods*2*(4 if batch=="dev" else 3),"strata")
    for (setting,regime,method,variant),part in blocks.items():
        need(len(part)==len({(x["group"],x["family"]) for x in part})==4*count,"stratum")
        report = summarize(part)
        old = blocks[setting,regime,"det",variant]
        report["added"] = sum(a["useful"]>b["useful"] for a,b in zip(part,old,strict=True))
        report["lost"] = sum(a["useful"]<b["useful"] for a,b in zip(part,old,strict=True))
        result[f"{setting}/{regime}/{method}/{variant}"] = report
    checks = [r["check"] for r in rows if r["check"] is not None]
    need(len(checks)==(64 if batch=="dev" else 1536),"replay count")
    return dict(batch=batch,checks=len(checks),max_abs=max(checks),rows=len(rows),
                by_setting_regime_margin_variant=result)


def pin_matrices():
    blocks,_,_,ranks = dictionary()
    out = {"names":list(bank.ACTIVE),"rank_cap":ranks.tolist(),"op2":blocks.tolist()}
    for flag in (True,False):
        a,beta,p,tr,bb,c,r = calibration(flag)
        out["calibrated" if flag else "unscreened"] = dict(cost=a,beta=beta.tolist(),
                bellec_beta=bb.tolist(),tr=tr.tolist(),c=c.tolist(),ball_radius=r.tolist())
    return out


def run(batch,predictor=compare,n_methods=len(METHODS),checks=None):
    numerical = test() if checks is None else checks
    mat = pin_matrices()
    from relief_fission import generate
    if batch=="dev":
        cases = ((g,generate(DEV,g)) for g in range(4))
        verify = identity_dev()
        settings = ("calibrated","known")
    else:
        from disclosed import cases26, identity26
        cases,verify,settings = cases26(),identity26(),("calibrated",)
    rows = []
    for group,scenes in cases:
        need(len(scenes)==(8 if batch=="dev" else 12),"case set")
        for scene in scenes:
            if batch=="disclosed":
                scene["released"] = True
            for setting in settings:
                rows.extend(evaluate(group,scene,setting,verify,predictor))
        if group<4 or (group+1)%8==0:
            print(batch,group+1,"groups",len(rows),"rows",flush=True)
    report = assemble(rows,batch,n_methods)
    report.update(tests=numerical,matrices=mat)
    if batch!="dev":
        from disclosed import vote
        report["post_disclosure_votes"] = vote(rows)
    return report


def echo(result):
    print("reference",result["checks"],result["max_abs"])
    for key,row in result["by_setting_regime_margin_variant"].items():
        if key.endswith("/full"):
            print(key,*(row[k] for k in ("action","useful","nonflat_useful","worse","gap")),
                  *np.round(row["gain"],6))
    for key,row in result.get("post_disclosure_votes",{}).items():
        print(key,row["votes"],row["useful"])


def match(x,y):
    if isinstance(x,dict):
        need(x.keys()==y.keys(),"fields")
        for k in x:
            match(x[k],y[k])
    elif isinstance(x,list):
        for a,b in zip(x,y,strict=True):
            match(a,b)
    elif isinstance(x,float):
        need(bool(np.isclose(x,y,atol=2e-11,rtol=1e-10)),(x,y))
    else:
        need(x==y,(x,y))


if __name__=="__main__":
    need(len(sys.argv)==3 and sys.argv[1] in ("dev","disclosed") and
         sys.argv[2] in ("--record","--check"),"batch.py dev|disclosed --record|--check")
    batch = sys.argv[1]
    path = HERE/(batch+".json")
    if batch=="disclosed":
        need((HERE/"dev.json").is_file(),"development first")
    result = run(batch)
    echo(result)
    if sys.argv[2]=="--record":
        with path.open("xb") as f:
            f.write((json.dumps(result,indent=2,allow_nan=False)+"\n").encode("ascii"))
    match(result,json.loads(path.read_bytes()))
    print("verified",path.name,hashlib.sha256(path.read_bytes()).hexdigest())
