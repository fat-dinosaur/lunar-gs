"""Adversarial E016 development audit. Only synthetic inputs, all decisions exact."""
import os
for name in ("OMP","MKL","OPENBLAS","NUMEXPR","BLIS","VECLIB"):
    os.environ[name+"_NUM_THREADS"]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"

from pathlib import Path
import csv
from io import StringIO
import json
from hashlib import sha256
from itertools import product
import subprocess
import sys
from worlds import (N,Q,Y,C,I,HALF,F,ZERO,SPARSE,DENSE,signature,catalogue,depth,
                    truth_check,nominal_positive_bound)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ALG = ROOT/"05_算法代码"
REV = "ab3f32c52097e7a91d23e224dc45a2706c7adc5c"
if not __debug__:
    raise ValueError("run without -O")


def pin():
    manifest = {}
    for name in ("mismatch_guard/guard","certified_patch/__init__","certified_patch/scan",
                 "morphology_guard/__init__","morphology_guard/_lp","morphology_guard/core",
                 "morphology_guard/geometry","relief_update/__init__","relief_update/relief_update"):
        p = ALG/(name+".py")
        raw = subprocess.check_output(["git","--no-replace-objects","show",
                                       REV+":"+p.relative_to(ROOT).as_posix()],cwd=ROOT)
        assert raw.replace(b"\r\n",b"\n")==p.read_bytes().replace(b"\r\n",b"\n"),name
        manifest[name] = sha256(raw).hexdigest()
    return manifest


LOCK = pin()
sys.path[:0] = [str(ALG/"mismatch_guard"),str(ALG)]
import numpy as np
import torch
from guard import Budget, guarded, outer_sets
from morphology_guard import protect, verify
from relief_update import refine
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)

BASE = Budget()
SLOPES = tuple((i,i+1,F(1,4)) for i in range(32))
BANK = {"point":(),"sparse":SPARSE,"dense":DENSE}


def cube(assignments):
    obs = np.full((2,N,N),Q//2,dtype=np.int32)
    for y,c in assignments.items():
        obs[:,y,:] = signature(c)
    return obs


def row(a):
    return tuple(F(float(b)) for b in a)


def within(block,t):
    return any(l<=256*t<=r for l,r in block)


def envelope(data,budget):
    r,pair = outer_sets(data,budget)
    assert r is not None and not r.empty
    for i,band in enumerate(r.rows):
        if i!=Y:
            assert all(within(block,0) for block in band)
    line = r.rows[Y]
    lo = tuple(F(block[0][0],256) for block in line)
    hi = tuple(F(block[-1][1],256) for block in line)
    return line,lo,hi,pair


def no_gs(lo,hi):
    return tuple(min(max(F(0),a),b) for a,b in zip(lo,hi))


def worst(x,t):
    return abs(x-t)-abs(t)


def audit_loss(x,lo,hi,js):
    """Original absolute losses at every end point, not the LP inequalities."""
    point = max(worst(x[i],v) for i in I for v in (lo[i],hi[i]))
    forms = {}
    for j in js:
        corners = product(*[(lo[k],hi[k]) for k in (j-4,j,j+4)])
        forms[j] = max(worst(depth(x,j),(a+b)/2-c) for a,c,b in corners)
    return point,forms


def row_form(j):
    return {j-4:HALF,j:-1,j+4:HALF}


def mobility_oracle(lo,hi,js):
    """For this experiment only. Zero pins + 1/4-slope distance transform."""
    assert all(u>=1 for u in hi)
    assert all(lo[i]<=0 for i in I if abs(i-C)>=4)
    locks = set() if not js else {C} if js==SPARSE else set(I)
    caps = [0 if i in locks else max(0,2*lo[i]) for i in I]
    return tuple(min(caps[j]+F(abs(i-j),4) for j in I) for i in I)


def lp_suite(lo,hi,gs,w):
    out,proofs = {},{}
    for bank,js in BANK.items():
        forms = [row_form(j) for j in js]
        for kind,mode,p in (("gs","proposal",gs),("proj","proposal",w),
                            ("risk","mae",None),("max","mobility",None)):
            key = bank+"_"+kind
            args = dict(proposal=p, mode=mode, slopes=SLOPES)
            r = protect(ZERO,lo,hi,forms,**args)
            assert verify(r,ZERO,lo,hi,forms,**args)
            x = r.x
            point,vals = audit_loss(x,lo,hi,js)
            assert point<=0 and all(v<=0 for v in vals.values())
            assert all(abs(x[i]-x[j])<=b for i,j,b in SLOPES)
            if kind=="max":
                assert x==mobility_oracle(lo,hi,js)
            if js:
                assert x[C]==0
            out[key]=x
            proofs[key]=dict(x=x,dual=r.dual,mode=r.mode,rows=js)
    return out,proofs


def predict(data):
    """One common predictor path. No terrain, hidden index or family identifier."""
    line,lo,hi,pair = envelope(data,BASE)
    w = no_gs(lo,hi)
    z = np.zeros((N,N),dtype=np.float64)
    gs = refine(data.astype(np.float32)/Q,z,np.array([[-.5,0.],[.5,0.]]),
                gsd_m=1.,steps=40,device="cpu")["residual_m"]
    assert np.isfinite(gs).all()
    p = row(gs[Y])
    assert np.array_equal(guarded(data,z,gs,BASE),z)
    # Conditional replay on the documented compliant plane. All other worlds
    # reuse this very same action for a counterfactual authorization audit.
    short = guarded(data,z,gs,BASE,verified_contract=True)
    assert np.all(np.delete(short,Y,0)==0)
    assert row(short[Y])==tuple(min(max(a,min(0,b)),max(0,b)) for a,b in zip(p,w))
    lp,proofs = lp_suite(lo,hi,p,w)
    actions = dict(stay=ZERO,raw=p,short=row(short[Y]),projection=w,**lp)
    for k in ("projection","short"):
        assert audit_loss(actions[k],lo,hi,())[0]<=0
    meta = dict(actual_input=signature(),sha256=sha256(data.astype("<i4").tobytes()+z.astype("<f8").tobytes()).hexdigest(),
                sets_tick256=line,lo=lo,hi=hi,profiles=actions,lp=proofs,
                proposal_sha256=sha256(gs.astype("<f8").tobytes()).hexdigest(),
                proposal_other_rows_L1=sum(abs(F(float(v))) for v in np.delete(gs,Y,0).flat),
                proposal_other_rows_moves=int(np.count_nonzero(np.delete(gs,Y,0))))
    return actions,meta,pair


def diagnostics(name,x,m):
    js = BANK.get(name.split("_")[0],())
    lo,hi = m["lo"],m["hi"]
    diff = [abs(x[i+1]-x[i]) for i in range(32)]
    other = m["proposal_other_rows_moves"] if name=="raw" else 0
    point,allrows = audit_loss(x,lo,hi,DENSE)
    return dict(method=name,moved=sum(bool(v) for v in x)+other,profile_l1=sum(map(abs,x)),
                at16=x[C],at15=x[C-1],d16=depth(x,C),d15=depth(x,C-1),
                outside_box=sum(not a<=v<=b for a,b,v in zip(lo,hi,x)),
                outside_set=sum(not within(block,v) for block,v in zip(m["sets_tick256"],x)),
                step_beyond_projection=sum(not 0<=v<=b for v,b in zip(x,m["profiles"]["projection"])),
                max_dx=max(diff),slope_violations=sum(v>F(1,4) for v in diff),
                worst_point_corner=point,worst_fixed_corner=max((allrows[j] for j in js),default=""),
                max_abs_D=max(abs(depth(x,j)) for j in DENSE))


def conditions(world,m,pair):
    slope,d,light,shared = truth_check(world)
    lo,hi=m["lo"],m["hi"]
    inside = [within(block,t) for block,t in zip(m["sets_tick256"],world.truth)]
    missed = [i for i in I if not inside[i]]
    hull = [i for i in I if not lo[i]<=world.truth[i]<=hi[i]]
    bins = sum(not int(pair[0][v,Y,i])<=shared[v][i+1]<=int(pair[1][v,Y,i]) for v in (0,1) for i in I)
    ok = slope<=F(1,4) and d<=F(1,16) and light==0
    if ok:
        assert not missed and not hull and bins==0
    return dict(name=world.name,slope=slope,shift=d,light=light,nominal=ok,
                union_missed=missed,box_missed=hull,shared_bins_missed=bins)


def assess(world,name,x,m,cond):
    truth = world.truth
    changed = [i for i in I if x[i]!=0]
    harm = [worst(a,t) for a,t in zip(x,truth)]
    changes = {j:worst(depth(x,j),depth(truth,j)) for j in DENSE}
    sig = BANK.get(name.split("_")[0],())
    off = m["proposal_other_rows_L1"] if name=="raw" else 0
    count = m["proposal_other_rows_moves"] if name=="raw" else 0
    prior = sum(map(abs,truth))/(N*N)
    now = (sum(abs(a-t) for a,t in zip(x,truth))+off)/(N*N)
    lost = cond["union_missed"]
    if cond["nominal"] and name!="raw":
        assert max(harm)<=0 and off==0 and all(changes[j]<=0 for j in sig)
    return dict(world=world.name,method=name,nominal=cond["nominal"],pixels=N*N,miss=len(lost),
                moved=len(changed)+count,miss_moved=len(set(changed)&set(lost)),prior=prior,mae=now,
                delta=now-prior,harmed=sum(h>0 for h in harm)+count,profile_max_harm=max(harm),
                off_profile_L1=off,d16_delta=changes[C],sparse_max_delta=max(changes[j] for j in SPARSE),
                dense_max_delta=max(changes.values()),dense_harmed=sum(a>0 for a in changes.values()),
                hidden_delta=changes.get(world.hidden,""))


def widened(data):
    more = {}
    for key,budget in [("shift",Budget(64)),("reflectance",Budget(light=2048))]:
        sets,lo,hi,_ = envelope(data,budget)
        assert all(within(block,0) for block in sets)
        assert no_gs(lo,hi)==ZERO
        more[key] = dict(shift128=budget.shift128,light=budget.light,at_C=(lo[C],hi[C]),
                         moves=0,zero_in_every_set=True)
    return more


def coverage():
    # Exact row factorization: one informative row, 32 uniform rows.
    # Column index varies, row permutations do not mix in the scanner.
    positions = range(8,25)
    tiled = cube({i:c for i,c in enumerate(positions)})
    outer,_ = outer_sets(tiled,BASE)
    assert outer is not None
    assert all(within(block,0) for line in outer.rows[len(positions):] for block in line)
    table = []
    for i,c in enumerate(positions):
        case = next(w for w in catalogue(c) if w.name=="notch")
        truth_check(case,c)
        line = outer.rows[i]
        missed = [j for j in I if not within(line[j],case.truth[j])]
        lost_hull = [j for j in I if not line[j][0][0]<=256*case.truth[j]<=line[j][-1][1]]
        x = no_gs([F(a[0][0],256) for a in line],[F(a[-1][1],256) for a in line])
        selected = [j for j in I if x[j]!=0]
        harms = [j for j in I if worst(x[j],case.truth[j])>0]
        table.append(dict(c=c,missed=missed,missed_box=lost_hull,moved=selected,harmed=harms,
                          left_rejected=c-1 in missed,delta=sum(worst(a,b) for a,b in zip(x,case.truth))/(N*N)))
    missing = [0]*(N*N)
    n = len(table)*N
    omitted = 0
    for entry in table:
        for y in I:
            for j in entry["missed"]:
                missing[y*N+j]+=1
            omitted += len(set(entry["missed"]) & set(entry["moved"]))
    denom = sum(len(entry["moved"]) for entry in table)*N
    return dict(cases=n,location_table=table,
                mean_cell=1-F(sum(missing),n*N*N),worst_fixed=1-F(max(missing),n),
                simultaneous=F(sum(not d["missed"] for d in table),len(table)),
                moved_n=denom,moved_missed=omitted,
                on_moved=1-F(omitted,denom) if denom else None,
                left_n=n,left_covered=N*sum(not d["left_rejected"] for d in table))


def records():
    data = cube({Y:C})
    acts,meta,pair = predict(data)
    # Apply frozen actions to all of the acquired, observationally equivalent
    # truths only here. No LP or GS choices below depend on any hidden index.
    tests,info = [],{}
    for world in catalogue():
        cond = conditions(world,meta,pair)
        info[world.name]=cond
        for name,x in acts.items():
            tests.append(assess(world,name,x,meta,cond))
    methods = [diagnostics(name,x,meta) for name,x in acts.items()]
    meta.update(worlds=info,lower_bound=nominal_positive_bound(),
                widened=widened(data),coverage=coverage(),source=LOCK,rev=REV)
    return methods,tests,meta


def csv_bytes(rows):
    f = StringIO()
    w = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def main():
    assert sys.argv[1:] in ([],["--record"])
    methods,tests,meta = records()
    parts = {"methods.csv":csv_bytes(methods),"tests.csv":csv_bytes(tests),
             "witness.json":(json.dumps(meta,default=str,indent=2,sort_keys=True)+"\n").encode()}
    for k,b in parts.items():
        f = HERE/k
        if sys.argv[1:]==["--record"] and not f.exists():
            with f.open("xb") as fd:
                fd.write(b)
        assert b==f.read_bytes(), k
        print(k,len(b),sha256(b).hexdigest())
    print("Python",sys.version.split()[0],"NumPy",np.__version__,"PyTorch",torch.__version__)
    print("centre upper/lower",meta["hi"][C],meta["lo"][C])
    print("selection",{k:v for k,v in meta["coverage"].items() if k!="location_table"})


if __name__=="__main__":
    main()
