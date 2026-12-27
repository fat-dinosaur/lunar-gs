"""R159 independent replay. No network or writes except explicit audit summaries here."""
import argparse
import json
import hashlib
import time
from pathlib import Path

import numpy as np

from origin import (HERE, BASE, PIDS, SHIFT, check, camera_api, grids, sources, quality_pass,
                    decode, read, safe_file, sha)
from metrics import T, C, batch_grid, local_peaks, midpoint_indices, bound_profile

KEYS = ("h","score","corr","contrast","upper","max_contrast","flags","possible","peaks","high")


def signature(arrays):
    digest = hashlib.sha256()
    for key in KEYS:
        z = arrays[key]
        if key not in ("peaks","high"):
            z = np.rint(np.nan_to_num(z.astype(float),nan=-10.,posinf=10.,neginf=-11.)*1e9)
        digest.update(z.astype("<i8").tobytes())
    return digest.hexdigest()


def greatest(a):
    check(np.isfinite(a).any(), "no finite max")
    return int(np.nanargmax(a))


def at(r,h,j):
    return dict(m=float(h[j]), corr=r["corr"][j].tolist(), rms_min=r["contrast"][j].tolist(),
                score=float(r["score"][j]) if np.isfinite(r["score"][j]) else None)


def compare(k,name,h,r,record):
    stem = BASE/"screen01"/f"k{k+7:02d}_{name}.npz"
    with np.load(safe_file(stem), allow_pickle=False) as f:
        check(set(f.files)==set(KEYS),"NPZ keys")
        src = {key:f[key] for key in KEYS}
    check(signature(src)==record["sha256_1e9"],"stored curve fingerprint")
    score = r["score"]
    peaks = local_peaks(score)
    high = [p for p in peaks if score[p[0]]>=T]
    r.update(h=h,peaks=np.asarray(peaks,int).reshape(-1,2),high=np.asarray(high,int).reshape(-1,2))
    delta = {}
    for key in KEYS:
        a,b = r[key],src[key]
        check(a.shape==b.shape, "shape "+key)
        if key in ("h","flags","possible","peaks","high"):
            check(np.array_equal(a,b), "discrete "+key)
        else:
            check(np.array_equal(np.isnan(a),np.isnan(b)) and not np.isinf(a).any()
                  and not np.isinf(b).any(), "nonfinite "+key)
            delta[key]=float(np.nanmax(abs(a-b)))
            check(delta[key] <= 1e-9,"numeric "+key)
    j = greatest(score)
    check(j == record["first_max_index"] and h[j] == record["first_max_m"] and
          abs(score[j]-record["max_score"]) < 1.e-9 and len(h)==record["n"] and
          int(np.isfinite(score).sum())==record["valid_score"] and k==record["k"]
          and record["shifts"] == [[0,0],list(SHIFT[name])], "stored maxima or shifts")
    check(not high and not r["possible"].any() and
          all(record[key]==[] for key in ("unknown_runs","possible_runs","spans","high")) and
          record["unknown"]==record["possible"]==0 and record["peaks"]==len(peaks) and
          record["reasons"]==["no_sample_witness"] and record["status"]=="reject", "decision differs")
    bc,bt = [bound_profile(r,x) for x in ("angle","table")]
    risk = greatest(bc)
    result = dict(k=k,scenario=name,n=len(h),valid=int(np.isfinite(score).sum()),maxima=len(peaks),
                  best=at(r,h,j),max_abs=delta,max_exchange=float(r["swap"].max()),
                  legacy_bound=float(bound_profile(r,"upper").max()),expanded_bound=float(bc[risk]),
                  table_bound=float(bt.max()),risk=at(r,h,risk),potential=int((bc>=T).sum()))
    return result,midpoint_indices(peaks,risk,len(h)),bc


def refine(cams,blocks,k,name,h,bc):
    """Adaptive subcells if any 0.02-px cell remains possible."""
    idx = np.flatnonzero(bc>=T)
    a = np.maximum(h[0],h[idx]-.25)
    b = np.minimum(h[-1],h[idx]+.25)
    used, best, hits = 0,None,0
    half = .25
    while len(a) and half > 1/512 and used+2*len(a)<=50000:
        z=(a+b)/2
        a,b=np.r_[a,z],np.r_[z,b]
        m=(a+b)/2
        half/=2
        r = batch_grid(cams,blocks,k,m,[name],half)[name]
        used+=len(m)
        hits+=int((r["score"]>=T).sum())
        if np.isfinite(r["score"]).any():
            candidate=at(r,m,greatest(r["score"]))
            if best is None or candidate["score"]>best["score"]:
                best=candidate
        keep = bound_profile(r,"angle")>=T
        a,b = a[keep],b[keep]
    return dict(used=used,remaining=len(a),best=best,hits=hits)


def blocks_for(k,data,qa):
    blocks=[]
    for i,pid in enumerate(PIDS):
        box=next(t["bounds"] for t in qa if t["k"]==k and t["pid"]==pid)
        img,q=decode(data[i],i,box)
        check(q["valid"]==q["size"] and abs(img).max()<1.001,"not all data valid")
        blocks.append((img,box[0],box[2]))
    return blocks


def one(cams,k,blocks,h):
    rec = json.loads(read(BASE/"screen01"/f"k{k+7:02d}.json"))
    check(rec["status"]=="reject" and rec["reasons"]==["failed_scenario"]
          and set(rec["curves"])==set(SHIFT), "panel")
    grid = batch_grid(cams,blocks,k,h,SHIFT)
    out = []
    for name,r in grid.items():
        row,idx,bc = compare(k,name,h,r,rec["curves"][name])
        row["adaptive"]=refine(cams,blocks,k,name,h,bc)
        z = (h[idx]+h[idx+1])/2
        mid = batch_grid(cams,blocks,k,z,[name])[name]
        m,score = mid["score"],r["score"]
        j=greatest(m)
        # A midpoint is within .25 m of BOTH ends, so test both angle and contrast implications.
        for end in (idx,idx+1):
            check(np.all(mid["corr"] <= r["upper"][end]+1.e-9) and
                  np.all(mid["contrast"] <= r["max_contrast"][end]+1.e-9) and
                  np.all(~np.isfinite(m) | (m<=bc[end]+1.e-9)), "midpoint escapes bound")
        ends=np.maximum(score[idx],score[idx+1])
        row.update(midpoints=len(z),valid_mid=int(np.isfinite(m).sum()),mid_best=at(mid,z,j),
                   mid_hits=int((m>=T).sum()),mid_exchange=float(mid["swap"].max()),
                   mid_above_both=int((m>ends).sum()),mid_comparable=int(np.isfinite(m+ends).sum()),
                   mid_gain=float(np.nanmax(m-ends)))
        out.append(row)
    return out


def report():
    start=time.perf_counter()
    data,identity=sources()
    all_h=grids()
    cams=camera_api().build("primary","A")
    check(tuple(cams)==PIDS,"camera order")
    qa=quality_pass(data,cams,all_h)
    rows=[]
    for k,h in all_h.items():
        blocks=blocks_for(k,data,qa)
        found=one(list(cams.values()),k,blocks,h)
        print(k,round(time.perf_counter()-start,1),
              [round(max(x[key] for x in found),6) for key in ("table_bound","expanded_bound","legacy_bound")],
              sum(x["midpoints"] for x in found),max(x["mid_best"]["score"] for x in found),flush=True)
        rows.extend(found)
        del blocks
    check(sum(r["n"] for r in rows)==944065 and len(rows)==75,"total")
    return dict(identity=identity,quality=qa,curves=rows)


def save(name,content,record):
    target=HERE/name
    b=(json.dumps(content,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    if record and not target.exists():
        with target.open("xb") as out:
            out.write(b)
    check(target.read_bytes()==b, "replay changed "+name)
    print(name,len(b),sha(b),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    save("replay.json",report(),args.record)
