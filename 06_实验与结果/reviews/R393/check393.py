"""R393 无参考校验。只读两个 E080 原件目录，绝不重建候选或调用训练。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
EXP = REV.parent
REC = EXP/"records"
HOME = REC/"E080"
ROOT = EXP.parent
SRC = ROOT/"05_算法代码/ellipsoid_gs"
N = 13580
ARMS = ("keep","guard","ncc","joint","flat","front","color","ncc_raw")
JOBS = ("keepA","keepB",*ARMS[1:])
PHOTO = "c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55"
SELECT = "82c7a549a491b912a7193f1e87a31cc17b9d6f69297707fc5e60eb20524b4d60"
CAND = "83595bb66bb155efe2f454dddb6761c6981b4b746496e194a912cf7d84204e80"
CPU = "4f2a9bfcc9c6cd1c53229d3613dd51974b3b644c2e45b0dd27ceedc338023599"
READY = "34d6aa214801e5fabec8e7f5ae0c0fc07a7d8b63773151218ec24a5cad0fe58c"
PRED = "40ec90924f4f9d88019481d365dda8ae7aba8b0e6065a693832509892dc11886"


def need(t,msg):
    if not t:
        raise ValueError(msg)


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p,*keys):
    with np.load(p,allow_pickle=False) as a:
        need(len(set(a.files))==len(a.files),"duplicate archive keys")
        return {k:a[k] for k in (keys or a.files)}


def eq(x,y):
    return x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes()


def equals(x,y,n=None):
    return set(x)==set(y) and all(eq(x[k][:n],y[k][:n]) for k in x)


def n(x):
    return int(np.count_nonzero(x))


def save(data,name,create):
    path = HERE/name
    if create:
        with path.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(data,f,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=1)
            f.write("\n")
    else:
        need(load(path)==data,"reproduction "+name)


def verify(sel,run):
    for root,pub,tag in ((sel,REV/"R399/selection.json",SELECT),(sel,HOME/"candidates.json",CAND),
                         (run,REV/"R392/cpu.json",CPU),(run,REV/"R392/ready.json",READY),
                         (run,HOME/"predictions.json",PRED)):
        need(sha(pub)==tag==sha(root/pub.name),"lock "+pub.name)
    a,c = load(sel/"selection.json"),load(sel/"candidates.json")
    k,r,p = (load(run/s) for s in ("cpu.json","ready.json","predictions.json"))
    for root,doc,own,count,source_count in ((sel,c,"candidates.json",180,30),(run,p,"predictions.json",1495,10)):
        files = doc["files"]
        need(len(files)==count and len(doc["config"]["code"])==source_count,"count")
        need(set(files)|{own}=={x.relative_to(root).as_posix() for x in root.rglob("*") if x.is_file()},
             "inventory")
        for path,h in files.items():
            f = root/path
            need(f.resolve()==f and sha(f)==h,"material "+path)
        for path,h in doc["config"]["code"].items():
            need(sha(ROOT/path)==h,"source "+path)
    need(len(a["files"])==154 and c["config"]==a["config"] and c["selection"]==SELECT and
         c["schema"]=="E080.candidates.v1" and c["status"]=="cpu_verified" and
         p["schema"]=="E080.predictions.v1" and p["config"]==k["config"] and
         r["cpu"]==CPU and p["ready"]==READY, "chain")
    for x,y in ((a,c),(k,r),(r,p)):
        need(x["files"].items()<=y["files"].items(), "stage drift")
    g,h = c["config"],p["config"]
    need(g["budget"]==128 and g["cap"]==32000000 and g["height"]==48 and g["grid"]==[48,396,.5]
         and g["sizes"]==[1.25,2.,3.] and g["key"]=="checked-int64-v1" and
         tuple(g["methods"])==tuple(h["roles"])==ARMS and g["valid"]==[493185]*2 and
         h["candidate"]==CAND and h["selection"]==SELECT and h["loss_mask"]==[351505]*2
         and h["seed"]==r["seed"]==62 and h["steps"]==r["steps"]==30,"config")
    need(c["parent_error"]<=1.e-7 and c["selection_resource"]==a["resource"] and
         c["audit_resource"]["charged_s"]<g["hard_seconds"]==1500 and
         max(doc["peak_bytes"] for doc in (a["resource"],c["audit_resource"]))<g["hard_bytes"]==1950*2**20
         and load(sel/"anchors.json")["accounting"]["max_resident"]<=g["cap"],"CPU ceilings")
    parent = load(REC/"E077/predictions.json")["config"]
    old = load(REC/"E073/predictions.json")["files"]
    need(g["photo"]==h["photo"]==parent["photo"]==PHOTO and
         g["source"]==h["source"]==parent["source"] and g["camera"]==h["camera"]==parent["camera"],
         "upstream")
    for path,h0 in parent["code"].items():
        if path.startswith("05_"):
            need(sha(ROOT/path)==h0,"instrument")
    for f,v in (("base.npz","adaptive/final.npz"),("base_view.npz","adaptive/final_view.npz"),
                ("base_right.npz","adaptive/final_right.npz"),("camera.json","settings.json")):
        need(p["files"][f]==g["source"][f]==old["zer/"+v],"zer")
    for a0 in ARMS:
        for name in ("trace.json","state.npz","cpu.npz"):
            need(c["files"][a0+"/"+name]==p["files"]["cpu/"+a0+"/"+name],"copy")
    return c,r,p


def schedule(equiv,added):
    reps = {"keep":"keepA"}
    actual = {j:j for j in JOBS[:2]}
    for role in ARMS[1:]:
        actual[role] = reps.setdefault(equiv[role],role)
    queue = list(dict.fromkeys(actual.values()))
    orders = []
    if added:
        for i in range(8):
            seq = queue.copy()
            random.Random(78100+i).shuffle(seq)
            orders.append(seq)
    return actual,orders


def origin(job):
    return "keep" if job in JOBS[:2] else job


def equivalence(run):
    keys = {}
    for role in ARMS:
        paths = [run/"cpu"/role/"state.npz",run/"ready"/(role+".npz")]
        paths += [run/role/("init"+s+".npz") for s in
                  ("","_reload","_reencoded","_view","_right","_native_view","_native_right")]
        key = []
        for path in paths:
            obj = read(path)
            key.append(tuple((k,v.dtype.str,v.shape,hashlib.sha256(v.tobytes()).hexdigest())
                             for k,v in sorted(obj.items())))
        keys[role] = key
    return {a:next(b for b in ARMS if keys[a]==keys[b]) for a in ARMS}


def physical(v,fb):
    return np.column_stack([fb/v["xyz"][:,2].astype(float),np.log(v["scale"].astype(float))])


def outside(v):
    return (v<[48,-11,-11,-11]) | (v>[396,-1.5,-1.5,-1.5])


def native(v):
    return np.column_stack([v["p"][:,2],v["s"]])


def encoded(fb,v):
    return np.column_stack([np.float32(fb)/v["xyz"][:,2].astype("f4"),
                            np.log(v["scale"].astype(float)).astype("f4")])


def roundtrip(fb,d):
    # float32 scalar/tensor reciprocal-multiply at export, array division at re-encoding.
    k = np.float32(fb)
    z = k*np.reciprocal(np.float32(d))
    dd = k/z
    zz = k*np.reciprocal(dd)
    return tuple(map(float,(z,dd,zz,k/zz)))


def terminal(folder,fb,last,trace):
    a,b = (read(folder/f) for f in ("final.npz","final_reload.npz"))
    digital = native(last)
    need(not outside(digital).any(),"end out")
    detail = {}
    for layer,val in (("export",physical(a,fb)),("read",encoded(fb,a)),("again",physical(b,fb))):
        bad = outside(val)
        need(not np.any(bad & (digital!=[48,-11,-11,-11]) & (digital!=[396,-1.5,-1.5,-1.5])),
             "interior violation")
        detail[layer] = {"old":bad[:N].sum(0).tolist(),"new":bad[N:].sum(0).tolist()}
    indices = np.flatnonzero(outside(physical(a,fb))[:,0] | outside(physical(b,fb))[:,0]
                             | outside(encoded(fb,a))[:,0])
    rows = []
    for i in indices:
        z,d,z2,d2 = roundtrip(fb,last["p"][i,2])
        need(a["xyz"][i,2]==z and encoded(fb,a)[i,0]==d and b["xyz"][i,2]==z2,
             "unexplained disparity")
        changes = {k:float(np.max(abs(a[k][i].astype(float)-b[k][i]))) for k in a}
        rows.append(dict(row=int(i), kernel=int(last["id"][i]),
                         first_boundary=int(np.flatnonzero(trace["p"][:,i,2]==last["p"][i,2])[0]),
                         native_d_px=float(last["p"][i,2]), max_abs_field_change=changes,
                         z_m=z,d_px=float(fb/z),encoded_px=d,reload_z_m=z2,reload_px=float(fb/z2),
                         next_encoding_px=d2))
    detail["rows"]=rows
    return detail


def weight(root,phase,base,n0):
    v = read(root/(phase+"_weights.npz"))
    state = read(root/(phase+"_reload.npz"))
    mass,fit = v["mass"],v["fit"]
    need(n0==N and len(mass)==len(state["id"]) and eq(v["id"],state["id"][N:])
         and np.isfinite(mass).all() and min(mass.min(),fit.min())>=0
         and not np.any((mass>0)&(v["radius"]<=0)),"weights")
    for x,y in ((mass[N:],v["direct"]),(fit[N:],v["train"])):
        need(np.allclose(x,y,rtol=5e-5,atol=1e-6) and eq(x>0,y>0),"contribution")
    den = v["isolated"]
    ratio = np.divide(v["direct"],den,where=den>0,out=np.zeros_like(den))
    need(eq(v["share"],ratio) and np.allclose(v["gray_mass"],v["direct"]*state["gray"][N:,None],
         rtol=0,atol=1.e-12),"shares")
    closure = []
    for j,suffix in enumerate(("_view","_right")):
        alpha = read(root/(phase+suffix+".npz"),"alpha")["alpha"].astype(float)
        cut = alpha[:,368:] if not j else alpha[:,:-368]
        for total,calc in ((alpha.sum(),mass[:,j].sum()),(cut.sum(),fit[:,j].sum())):
            closure.append(float(abs(total-calc)/max(1.,total)))
    need(max(closure)<1.e-5, "masked weight sums")
    old,new = (base>0).all(1), (mass[:N]>0).all(1)
    positive = (v["direct"]>0).all(1)
    return dict(count=len(positive), both=n(positive), half=n((ratio>=.5).all(1)),
                fit=n((v["train"]>0).all(1)), near=n(v["near"]), positive_no_near=n(~v["near"]&positive),
                closure=max(closure), absent=(v["direct"]==0).sum(0).tolist(),
                old_lost=n(old&~new), old_gained=n(~old&new), old_loss_001=((base-mass[:N])>.01).sum(0).tolist(),
                old_mass_change=(mass[:N]-base).sum(0).tolist(), total=v["direct"].sum(0).tolist())


def audit(sel,run):
    c,r,p = verify(sel,run)
    fb = p["config"]["camera"]["fx"]*p["config"]["camera"]["base"]
    base,raw = read(run/"base.npz"), read(run/"parent.npz")
    original = outside(physical(base,fb))
    need(n(original.any(1))==31 and not original[:,0].any(),"base outside")
    eqv = equivalence(run)
    count = len(read(sel/"guard/state.npz","id")["id"])-N
    mapping,orders = schedule(eqv,count)
    for obj in (p,r):
        need(obj["mapping"]==mapping and obj["orders"]==orders and obj["equivalent"]==eqv
             and obj["stopped"]==(count==0),"equivalence and randomisation")
    need(c["allow_after_native_check"]==bool(count) and r["guard_moves"]==count,"stop rule")
    need(len(p["blocks"])==len(orders) and sum(map(len,orders))==p["independent_runs"],"blocks")
    record = dict(lock=PRED,selection=SELECT,candidate=CAND,ready=READY,roles=eqv,orders=orders,
                  mapping=mapping,initial={},runs={},original_outside=n(original.any(1)))
    old = read(run/"keep/init_weights.npz","mass")["mass"]
    for role in ARMS:
        disk = read(sel/role/"state.npz")
        start = read(run/"ready"/(role+".npz"))
        need(equals(disk,base,N) and equals(raw,start,N),"prefix")
        need(not outside(native(start)).any(),"trainable")
        for suffix in ("","_reload","_reencoded"):
            v = read(run/role/("init"+suffix+".npz"))
            need(equals(v,read(run/"keep"/("init"+suffix+".npz")),N),"init identity")
            if suffix=="_reencoded":
                need(not outside(native(v)).any(),"second init")
                continue
            for field in (v,disk):
                bad = outside(physical(field,fb))
                need(eq(original,bad[:N]) and not bad[N:].any(),"init physical")
        w = weight(run/role,"init",old,N)
        need(w["count"]==c["roles"][role]["moves"] and w["both"]==r["roles"][role]["actual"]["positive"]
             and w["half"]==r["roles"][role]["actual"]["half"], "new contribution")
        record["initial"][role]=w
    last,prev = 0,None
    seals,keeps = set(),set()
    for i,seq in enumerate(orders):
        key = "b"+str(i)
        chain = load(run/(key+".json"))
        need(chain["previous"]==prev and chain["ready"]==READY and chain["start_ns"]>last
             and chain["order"]==seq and set(chain["completed"])==set(seq),"chain")
        last,prev = chain["start_ns"],sha(run/(key+".json"))
        for j,job in enumerate(seq):
            name = key+"_"+job
            folder = run/name
            done = load(folder/"complete.json")
            need(chain["completed"][job]==sha(folder/"complete.json") and
                 last<done["start_ns"]<done["end_ns"] and done["step"]==30 and
                 done["source"]==origin(job) and done["weights"]==sha(folder/"final_weights.npz"),
                 "individual clock")
            last = done["end_ns"]
            source = read(run/"ready"/(origin(job)+".npz"))
            need(equals(source,read(run/"ready"/(name+".npz"))),"restart")
            trace = read(folder/"trace.npz")
            end = read(folder/"end.npz")
            hist = read(folder/"history.npz")
            need(np.array_equal(trace["step"],np.arange(31)) and len(trace["loss"])==30 and
                 np.isfinite(trace["loss"]).all(),"30 events")
            moved = np.zeros(30,bool)
            for k in ("p","q","s","a","c"):
                y = trace[k]
                need(eq(y[0],source[k]) and eq(y[-1],end[k]) and np.isfinite(y).all()
                     and hist[k+"_step"].item()==30,"step")
                moved |= (y[1:]!=y[:-1]).any((1,2))
            need(moved.all() and trace["p"][:,:,2].min()>=48 and trace["p"][:,:,2].max()<=396
                 and trace["s"].min()>=-11 and trace["s"].max()<=-1.5,"trace bounds")
            trace_sha = sha(folder/"trace.npz")
            seals.add(trace_sha)
            if job in JOBS[:2]:
                keeps.add(sha(folder/"end.npz"))
            measure = weight(folder,"final",old,N)
            measure.update(position=j+1, boundary=terminal(folder,fb,end,trace),
                           start=float(trace["loss"][0]),last=float(trace["loss"][-1]))
            record["runs"][name]=measure
            del trace,hist
        need(last<chain["end_ns"],"clock")
        last = chain["end_ns"]
        print(key, "independent checks complete",flush=True)
    record.update(unique_end_keeps=len(keeps),unique_traces=len(seals),updates=30*len(record["runs"]))
    # Additional frozen read-only verifier checks each decoded parameter, view, lower-level
    # report, terminal moments and Adam step bounds. No renderer or optimiser is loaded.
    sys.path.insert(0,str(SRC))
    import verify80
    need(verify80.build(run)==p,"frozen verifier")
    return record


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("--save",action="store_true")
    a=parser.parse_args()
    save(audit(a.selection,a.run),"chain.json",a.save)
