"""Reconstruct truth, compute exact gain thresholds before opening author's tables."""
from rebuild import (REP,REC,REV,SEALED,HERE,COPY,SEED,WORK,PUBLIC,PKG,BASE,
                     roots,blob,sha,emit,write,lock,json)
from worlds import PIX,LABELS,tagged,family,init_only
from collections import Counter
from csv import DictWriter
from fractions import Fraction as F
from math import comb
from io import StringIO
import numpy as np

METHODS = ("initial","proposal","half","loose","single","guard","T","Tplus")
STRONG = ("pit","hill")
FIELDS = ("proposal","half","loose","single","guard","lower","upper")


def csvdata(rows):
    stream = StringIO()
    f = DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    f.writeheader()
    f.writerows(rows)
    return stream.getvalue().encode()


def keep(p,raw):
    if p.exists():
        assert p.read_bytes()==raw,p
    else:
        write(p,raw)


def mean(values):
    data = list(values)
    return sum(data,F())/len(data)


def evaluate(v,z,truth,area,pr):
    # Decode binary64 to common power-of-two denominator, then use unbounded
    # integers even for squared errors. Never compare rounded CSV means.
    raw = [x.as_integer_ratio() for x in v.ravel().tolist()]
    D = max(64,max(y for x,y in raw))
    y = [n*(D//d) for n,d in raw]
    err = [u-t*(D//64) for u,t in zip(y,truth)]
    loss = list(map(abs,err))
    harm = [e-abs(t-a)*(D//64) for e,t,a in zip(loss,truth,(64*z).astype(int).ravel().tolist())]
    rim,floor = area
    depth = abs(F(sum(err[i] for i in rim),len(rim)*D)-F(sum(err[i] for i in floor),len(floor)*D))
    move = v!=z
    mae = F(sum(loss),PIX*D)
    mse = F(sum(x*x for x in err),PIX*D*D)
    assert mae**2<=mse<=F(max(loss),D)**2
    # Separate floating cross-check of units, outside the exact decisions.
    e = v.ravel()-np.asarray(truth,dtype=float)/64
    assert abs(float(mse)-float(np.dot(e,e))/PIX)<1e-11
    return dict(mae_m=mae,mse_m2=mse,
                depth_error_m=depth,changed=int(move.sum()),harmed=sum(x>0 for x in harm),
                max_harm_m=F(max(0,max(harm)),D),improved=sum(x<0 for x in harm),
                full=int((move & (v==pr)).sum()),proposed=int((pr!=z).sum()))


def package():
    h,s = roots()
    assert (PUBLIC/"input.json").read_bytes()==blob(REP+"/input.json",SEALED)
    assert (PKG/"prediction.json").read_bytes()==blob(REP+"/prediction.json",SEALED)
    pin = json.loads((PKG/"prediction.json").read_bytes())
    src = json.loads((PUBLIC/"input.json").read_bytes())
    seed = bytes.fromhex(SEED.read_text("ascii"))
    ack = json.loads(blob(REP+"/commitment.json",SEALED))
    assert tuple(pin["order"])==FIELDS and pin["inputs_sha256"]==h
    assert src["code"]==pin["code"]==ack["code"]==sha(blob(REP+"/freeze.json",SEALED))
    assert src["seed_commitment"]==ack["seed_commitment"]==sha(seed)
    assert src["constructed_nonempty"] is True
    logs = []
    for i in range(2):
        lines = (BASE/f"worker{i}.txt").read_text("ascii").splitlines()
        jobs = [ln.split()[:3] for ln in lines if len(ln.split())==4 and ln.split()[1]=="512"]
        assert len(jobs)==256
        assert [(int(n),k) for n,_,k in jobs]==list(enumerate(sorted(src["inputs"]),1))[i::2]
        logs.append(len(jobs))
    assert len(src["inputs"])==len(pin["predictions"])==512
    for p,raw in lock():
        assert (COPY/p).read_bytes()==raw
    return src["inputs"],pin["predictions"],seed,dict(inputs=h,outputs=s,commitment=sha(seed),
                                                       code=src["code"],workers=logs)


def rows():
    inputs,preds,seed,meta = package()
    seen = set()
    totals = Counter()
    pack = {}
    params = []
    words = []
    for g in range(64):
        twins = None
        for case,key,raw,z,t,r,(da,db),square,boxes,sensor,par in family(seed,g):
            assert key not in seen
            seen.add(key)
            assert sha(raw)==inputs[key] and (PUBLIC/"inbox"/(key+".bin")).read_bytes()==raw and len(raw)==17424
            payload = (PKG/"outputs"/(key+".bin")).read_bytes()
            assert len(payload)==60984 and sha(payload)==preds[key]
            data = np.frombuffer(payload,dtype="<f8").reshape(7,33,33)
            assert np.isfinite(data).all()
            pr,half,loose,single,guard,lo,hi = data
            y = t/64
            assert np.array_equal(half,(pr+z)/2)
            assert ((lo<=y)&(y<=hi)&(lo>=-4)&(hi<=4)).all()
            assert ((lo*256%1==0)&(hi*256%1==0)).all()
            near = np.minimum(hi,np.maximum(lo,z))
            assert np.array_equal(guard,np.clip(near,np.minimum(z,pr),np.maximum(z,pr)))
            if case=="up":
                twins = (raw,payload,boxes.copy())
            if case=="down":
                assert twins[0]==raw and twins[1]==payload and np.array_equal(twins[2],boxes)
                assert ((lo<=-2)&(hi>=2)).all()
                totals["twin_pairs"]+=1
            if case=="pit":
                params.append(dict(group=g,square=bool(square),d0=da,d1=db,cx=par[0],cy=par[1],
                                   intercept=par[2],dx=par[3],dy=par[4],bias=par[5]))
            for name in sensor:
                if name.startswith("max"):
                    totals[name] = max(totals[name],sensor[name])
                else:
                    totals[name] += sensor[name]
            totals["covered_interior"] += 2*PIX
            totals["covered_halo"] += 2*33*2
            assert (abs(z)*64<=256).all() and ((64*z)%1==0).all()
            for v in (loose,single,guard):
                for ref in (pr,y,guard):
                    assert ((v>=np.minimum(z,ref))&(v<=np.maximum(z,ref))).all()
                if case in ("up","down","null"):
                    assert np.array_equal(z,v)
            T,Tplus,nd = init_only(z)
            if case=="pit":
                totals["identified_bias_groups"]+=int(nd==1)
            mask = (np.flatnonzero((r>=11)&(r<=13)).tolist(),np.flatnonzero(r<=3).tolist())
            for m,v in zip(METHODS,(z,pr,half,loose,single,guard,T,Tplus),strict=True):
                vals = evaluate(v,z,t.ravel().tolist(),mask,pr)
                if m not in ("proposal","half"):
                    assert vals["improved"]==vals["changed"] and vals["harmed"]==0
                base = dict(group=g,scene=case,key=key,shape="square" if square else "euclidean",
                            d0_128=da,d1_128=db,method=m)
                entry = dict(**base,**vals,separated=int((lo>z).sum()+(hi<z).sum()))
                pack[g,case,m] = entry
                words.append(entry)
        if g%8==7:
            print("freshly decoded groups",g+1,flush=True)
    assert seen==set(inputs)==set(preds)
    totals["unique_inputs"]=len(set(inputs.values()))
    totals["unique_predictions"]=len(set(preds.values()))
    totals["exact_raw_inputs"]=totals["sealed_outputs"]=len(seen)
    totals["square_groups"]=sum(d["square"] for d in params)
    totals["distinct_shifts"]=len(set((d["d0"],d["d1"]) for d in params))
    totals["distinct_rng_seeds"]=len(set(tagged(seed,"group/"+str(i)) for i in range(64)))
    totals["zero_disparity_offset_groups"]=sum(d["d0"]==d["d1"] for d in params)
    keep(BASE/"independent.csv",csvdata(words))
    keep(BASE/"parameters.csv",csvdata(params))
    return pack,dict(package=meta,count=dict(totals),exact_csv=sha(csvdata(words)),
                     parameters_csv=sha(csvdata(params)))

def combine(pack,label,subset,m):
    points = [pack[i,j,m] for i in range(64) for j in subset]
    n = PIX*len(points)
    def total(k):
        return sum(o[k] for o in points)
    def avg(k):
        return F(total(k),len(points))
    a = dict(scenes=label,method=m,cells=n,mae_m=avg("mae_m"),mse_m2=avg("mse_m2"),
             depth_error_m=avg("depth_error_m"),harmed=total("harmed"),
             max_harm_m=max(p["max_harm_m"] for p in points),motion=F(total("changed"),n),
             changed=total("changed"),improved=total("improved"),unchanged=n-total("changed"))
    if m in ("loose","single","guard"):
        a.update(moved_proposals=total("proposed"),refused=total("proposed")-total("changed"),
                 full=total("full"),partial=total("changed")-total("full"))
        assert a["refused"]>=0
    if m=="guard":
        a.update(separated=total("separated"),not_aligned=total("separated")-total("changed"))
    return a


def aggregates(pack):
    return [combine(pack,label,levels,m) for label,levels in (
        *[(k,(k,)) for k in LABELS],("strong",STRONG),("all",LABELS)) for m in METHODS]


def trial(pack,g,subset,algorithm):
    def mae(m):
        return mean(pack[g,k,m]["mae_m"] for k in subset)
    count = sum(pack[g,k,algorithm]["changed"] for k in subset)
    n = PIX*len(subset)
    gain,inc = mae("initial")-mae(algorithm),mae("single")-mae(algorithm)
    return dict(group=g,improvement_m=gain,increment_m=inc,motion=F(count,n),moves=count,
                H1=gain*40>=1 and count*25>=2*n,H2=inc*200>=1)


def tail(k):
    # Pascal recurrence, cumulative exact binomial coefficient
    row = [1]
    for _ in range(64):
        row = [x+y for x,y in zip(row+[0],[0]+row)]
    assert sum(row)==2**64
    return F(sum(row[k:]),2**64)


def results(pack):
    tested = [trial(pack,i,STRONG,"guard") for i in range(64)]
    counts = Counter((r["H1"],r["H2"]) for r in tested)
    h = dict(joint={f"{int(i)}{int(j)}":counts[i,j] for i in (False,True) for j in (False,True)})
    for name in ("H1","H2"):
        k = sum(r[name] for r in tested)
        p = tail(k)
        h[name]=dict(qualified=k,p=p,p_adjusted=min(F(1),p*2),reject=p<=F(1,40),decimal=float(p))
    assert tail(40)>F(1,40)>=tail(41)
    h["tail40"]=tail(40)
    h["tail41"]=tail(41)
    for field,target in (("improvement_m",F(1,40)),("increment_m",F(1,200)),("motion",F(2,25))):
        v = min(tested,key=lambda r:abs(r[field]-target))
        h[field]=dict(mean=mean(r[field] for r in tested),closest_group=v["group"],
                      signed_margin=v[field]-target,min=min(r[field] for r in tested),
                      max=max(r[field] for r in tested))
    h["diagnostic"] = {}
    for name in ("pit","hill"):
        h["diagnostic"][name] = {q:sum(trial(pack,i,(name,),"guard")[q] for i in range(64))
                                   for q in ("H1","H2")}
    for name in ("T","Tplus"):
        h["diagnostic"][name+"_H1"] = sum(trial(pack,i,STRONG,name)["H1"] for i in range(64))
    h["joint_only_extra"] = dict(qualified=counts[True,True],p=tail(counts[True,True]))
    return tested,h


def main():
    pack,info = rows()
    tested,stats = results(pack)
    agg = aggregates(pack)
    keep(BASE/"totals.json",json.dumps(agg,sort_keys=True,default=str).encode())
    groups = csvdata(tested)
    table = []
    for a in agg:
        fields = {k:v for k,v in a.items() if k not in ("moved_proposals","separated","not_aligned",
                                                         "refused","partial","full")}
        fields.update({k:a.get(k,"") for k in ("moved_proposals","separated","not_aligned","refused","partial","full")})
        table.append({k:f"{float(v):.12g}" if isinstance(v,F) else v for k,v in fields.items()})
    stream = csvdata(table)
    emit("estimate.json",dict(**info,tests=stats,groups_csv=sha(groups),table_csv=sha(stream),
                              aggregate_digest=sha((BASE/"totals.json").read_bytes())))
    keep(HERE/"groups.csv",groups)
    keep(HERE/"estimated.csv",stream)
    print(info["count"],stats,flush=True)
    for a in table:
        if a["scenes"] in ("strong","all"):
            print(a["scenes"],a["method"],a["mae_m"],a["changed"],a["harmed"],flush=True)


if __name__=="__main__":
    main()
