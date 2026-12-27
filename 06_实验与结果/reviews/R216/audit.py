"""R216. All coordinates/optics from the public synthetic R201 implementation."""
import csv
import io
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"R201"
sys.path.insert(0, str(OLD))
import render as r
import score as s
import theory as t

PHASES = dict(a=slice(0,49), b=slice(49,85), pooled=slice(0,85))
TAGS = ("raw","box","ray")


def image(params, n, i):
    x, wt, heights, error = r.chart(params,n,i)
    ph, amp = params
    z = r.FREQ*(x@t.BASIS.T)+ph
    norm = np.concatenate((-(np.cos(z)*amp)@t.BASIS, np.ones_like(z[..., :1])),axis=-1)
    u, v = norm@t.S[i], norm@t.V[i]
    assert min(u.min(),v.min())>0
    f = (u/(u+v))*((t.S[i,2]+t.V[i,2])/t.S[i,2])
    # Same image-plane offset on any vertically translated candidate.
    pred = np.broadcast_to(f[:1], f.shape).copy()
    pred[1] = 1.
    m = .12*np.sin(z).sum(axis=-1)
    materials = dict(plain=np.ones_like(m))
    if amp[0]==amp[1]:
        materials.update(sync=1+m, reciprocal=1/(1+m), negative=1-m)
    views = {}
    for name, rho in materials.items():
        raw = (rho*f)@wt
        views[name] = r.GAIN*np.stack([raw,raw/(pred@wt),(rho*f/pred)@wt])
    return views, heights, error


def residual(y):
    delta = np.log(y[...,0])-np.log(y[...,1])
    out = np.sqrt(np.mean((delta-delta.mean(axis=1,keepdims=True))**2,axis=1))
    # Check with unordered differences, where centering cancels identically.
    l, k = np.triu_indices(y.shape[1],1)
    other = np.log(y[...,0]/y[...,1])
    check = np.linalg.norm(other[:,l]-other[:,k],axis=1)/y.shape[1]
    assert np.max(abs(out-check)) < 1e-14
    return out


def evaluate(n):
    decisions, detail = [], []
    for j in range(12):
        for ratio in t.RATIOS:
            params = r.scene(j,ratio)
            x,h,rx = image(params,n,0)
            y,k,ry = image(params,n,1)
            assert np.array_equal(h,k)
            for mat in x:
                for mode, data in zip(TAGS,np.stack([x[mat],y[mat]],axis=-1),strict=True):
                    assert np.min(data)>0 and np.isfinite(data).all()
                    row = dict(j=j,ratio="%d_%d"%ratio,mat=mat,mode=mode)
                    corr, rms, valid = s.phase_scores(data)
                    choice, hits = s.choose(corr,valid,h)
                    key = dict(row)
                    row.update(old_a=choice["a"],old_b=choice["b"],old_status=choice["outcome"],
                               old_reason=choice["reason"],ray_error=max(rx,ry))
                    for phase, section in PHASES.items():
                        values = residual(data[:,section,:])
                        order = np.argsort(values,kind="stable")
                        row[phase] = r.CAND[order[0]]
                        row[phase+"_gap"] = values[order[1]]-values[order[0]]
                        row[phase+"_ratio"] = values[0]/values[2]
                        row[phase+"_true"] = values[0]
                        detail.append(dict(**key,phase=phase,**dict(zip(r.CAND,values,strict=True))))
                    row["both"] = row["a"] if row["a"]==row["b"] else "split"
                    row["old"] = ("reject" if row["old_status"]=="reject" else
                                  row["old_a"] if row["old_a"]==row["old_b"] else "split")
                    decisions.append(row)
    assert len(decisions)==216 and len(detail)==648
    return decisions, detail


def summary(rows):
    for mat in ("sync","reciprocal","negative","plain"):
        for mode in TAGS:
            z = [row for row in rows if row["mat"]==mat and row["mode"]==mode]
            assert len(z)==(36 if mat=="plain" else 12)
            print(mat,mode,len(z),*(dict(Counter(row[k] for row in z)) for k in ("both","pooled","old")),
                  "maxT, maxT/up4, minGap",
                  *(format(fn(row[p+"_"+key] for row in z for p in "ab"),".9g")
                    for key,fn in (("true",max),("ratio",max),("gap",min))))


def check_original(rows):
    with (OLD/"decision.csv").open(encoding="ascii",newline="") as f:
        original = {(int(k["j"]),k["ratio"],k["material"],k["mode"]): k
                    for k in csv.DictReader(f) if k["law"]=="LS"}
    count = 0
    for row in rows:
        if row["mat"] not in ("plain","sync") or row["mode"]=="ray":
            continue
        ref = original[row["j"],row["ratio"],"plain" if row["mat"]=="plain" else "sines",
                       "raw" if row["mode"]=="raw" else "matched"]
        assert all(row["old_"+k]==ref["outcome" if k=="status" else k]
                   for k in ("a","b","status","reason"))
        count += 1
    assert count==96
    # Reproduce original brightness independently using R201's public renderer.
    worst = 0.
    for j in range(12):
        for ratio in t.RATIOS:
            params = r.scene(j,ratio)
            original_y,_,_ = r.render(params,3)
            for i in (0,1):
                signals,_,_ = image(params,3,i)
                for name in ("plain","sync"):
                    if name in signals:
                        old = original_y[:2,1,int(name=="sync"),:,:,i]
                        worst = max(worst,float(abs(signals[name][:2]-old).max()))
    assert worst<1e-14
    return dict(decisions=count,brightness_max_abs=worst)


def compare(a,b,c,d):
    fields = ("j","ratio","mat","mode","phase")
    diff = 0.
    for x,y in zip(b,d,strict=True):
        assert all(x[k]==y[k] for k in fields)
        diff = max(diff,*(float(abs(x[k]-y[k])) for k in r.CAND))
    keys = ("a","b","pooled","old_a","old_b","old_reason","old_status")
    changes = [(x["j"],x["ratio"],x["mat"],x["mode"],k,x[k],y[k])
               for x,y in zip(a,c,strict=True) for k in keys if x[k]!=y[k]]
    return dict(max_abs=diff,changes=changes,max_inverse_m=max(float(x["ray_error"]) for x in a+c))


def metrics(rows,detail):
    result = {}
    for mat in ("sync","reciprocal","negative","plain"):
        for mode in TAGS:
            z = [q for q in rows if (q["mat"],q["mode"])==(mat,mode)]
            v = [q for q in detail if (q["mat"],q["mode"])==(mat,mode) and q["phase"]!="pooled"]
            assert len(v)==2*len(z)
            def joint(k,limit):
                return sum(int(max(q["a_"+k],q["b_"+k])<limit) for q in z)
            closest = [min(r.CAND[1:],key=lambda k:q[k]) for q in v]
            result[mat+"_"+mode] = dict(n=len(z),both=Counter(q["both"] for q in z),
                pooled=Counter(q["pooled"] for q in z),original=Counter(q["old"] for q in z),
                quarter=joint("ratio",.25),below_001=joint("true",.001),
                min_gap=float(min(q[p+"_gap"] for q in z for p in "ab")),
                max_true=float(max(q["true"] for q in v)),
                max_ratio=float(max(q["true"]/q["up4"] for q in v)),
                max_ratio_down=float(max(q["true"]/q["down4"] for q in v)),
                best_wrong_phase=Counter(closest),
                max_ratio_best_wrong=float(max(q["true"]/q[c] for q,c in zip(v,closest,strict=True))))
    return result


def csv_string(records):
    f = io.StringIO()
    writer = csv.DictWriter(f,list(records[0]),lineterminator="\n")
    writer.writeheader()
    for row in records:
        writer.writerow({k:format(v,".14g") if isinstance(v,(float,np.floating)) else v
                         for k,v in row.items()})
    return f.getvalue()


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--create"]):
        raise ValueError("run without -O, optional --create for first record only")
    rows, detail = evaluate(3)
    summary(rows)
    checks = dict(original=check_original(rows),stress=compare(rows,detail,*evaluate(5)))
    print(checks)
    checks["groups"] = metrics(rows,detail)
    for name,text in (("windows.csv",csv_string(rows)),("rms.csv",csv_string(detail)),
                      ("report.json",json.dumps(checks,indent=2,allow_nan=False)+"\n")):
        dest = HERE/name
        if sys.argv[1:]:
            with dest.open("x",encoding="ascii",newline="\n") as f:
                f.write(text)
        elif dest.read_text(encoding="ascii")!=text:
            raise RuntimeError(name)
        print(name,len(text))
