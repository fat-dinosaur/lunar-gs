"""Independent E014 decisions. In-memory inputs only. No repository imports."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import csv
from io import StringIO
import json
import math
import re

ORBIT = (876,1216,1911,2432,2954,3475,3997,4518,5388,5561,6431,7474,8169,10079,10254,10949)
METHOD = ("plane","stereo","prior","gs","inverse","joint","traditional","p_direct","p_gs","p_inverse")
MASK = ("common","fixed","common6")
PRIMARY = ("common6","prior","gs")
PAIRS = (PRIMARY,)+tuple(("common",b,"p_gs") for b in
                         ("prior","p_direct","p_inverse","gs","traditional","stereo"))
IDS = tuple(f"{i:03d}" for i in range(1,437))
SCHEMA = "E014.image-only.1"
THRESHOLD = F(1,100)


def require(ok,why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def wire(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()


def unpack(raw,expected,canonical=True):
    require(type(raw) is bytes and digest(raw)==expected,"bytes or digest")
    def unique(items):
        d = dict(items)
        require(len(d)==len(items),"duplicate JSON key")
        return d
    obj=json.loads(raw.decode("utf8"),object_pairs_hook=unique)
    if canonical:
        require(wire(obj)==raw,"noncanonical record")
    return obj


def binding(pos,job):
    return dict(schema=SCHEMA,role="evaluation",position=pos,job_sha256=job,
                methods=list(METHOD),masks=list(MASK),pids=["M1112885551RC","M1112899753RC"],
                frame="MOON_ME_DE421",reference_radius_m=1737400,height_unit="m",
                shape=[129,129],axes=["south","east"],step_m=1.5,kernel="P1-uniform-disc",
                diameter_m=5.,pressure_radii_m=[3,6],pressure_axis_m=[i*.75 for i in range(-8,9)])


def read_seal(files,*,prediction_sha256,job_sha256):
    """Input flat dict[str,bytes]. Pins must come from outside this package."""
    require(set(files)=={"prediction.json",*(i+".json" for i in IDS)},"inventory")
    manifest=unpack(files["prediction.json"],prediction_sha256)
    require(manifest["schema"]==SCHEMA and
            manifest["job_sha256"]==job_sha256==digest(wire(manifest["job"])),"job")
    result=[]
    for k,entry in zip(IDS,manifest["records"],strict=True):
        r=unpack(files[k+".json"],entry["receipt_sha256"])
        pos=r["binding"]["position"]
        require(k==entry["key"]==pos["key"] and pos["site"]==entry["site"] and
                entry["status"]==r["result"]["status"] and
                r["binding"]["job_sha256"]==job_sha256,"sealed station")
        result.append(r)
    return result


def number(v):
    return type(v) is int or (type(v) is float and math.isfinite(v))


def vector(d,n,field):
    hit,vals=d[field+"_full"],d[field+"_m"]
    require(type(hit) is bool and type(vals) is list and len(vals)==n,"flag/shape")
    require(all(number(v) if hit else v is None for v in vals),"missing or filled value")
    return hit


def collect(rows,order,expected_edges):
    """Check score-relevant identity, nesting and masses. No map/signature authority."""
    seen,spots,seq,edges,frames,sites=set(),{},[],[],set(),set()
    mass=Counter()
    require(type(rows) in (tuple,list) and len(rows)==436,"receipt count")
    job=rows[0]["binding"]["job_sha256"]
    require(type(job) is str and re.fullmatch("[a-f0-9]{64}",job),"job pin")
    for key,r in zip(IDS,rows,strict=True):
        b=r["binding"]
        pos=b["position"]
        o,w=pos["orbit"],pos["site"]
        require(wire(b)==wire(binding(pos,job)) and digest(wire(b))==r["signature"],"binding")
        require(type(o) is int and o in ORBIT and pos["key"]==key and
                type(w) is str and w not in sites,"key/site/orbit")
        sites.add(w)
        keys=[s["key"] for s in r["spots"]]
        require(keys and keys==pos["point_keys"] and len(set(keys))==len(keys),"spot order")
        ok=r["result"]["status"]=="ok"
        local=set()
        for s in r["spots"]:
            k=s["key"]
            f,i=s["record"],s["spot"]
            require(type(f) is int and type(i) is int and 1<=i<=5 and
                    k==f"{o}/{f}/{i}" and k not in spots,"spot identity")
            spots[k]=s
            seq.append((w,k))
            local.add((o,f))
            for kind in ("point","disc"):
                c,a,p=(vector(s[d],6 if d=="common6" else 10,kind) for d in ("common","common6","fixed"))
                require(c<=a<=p and (ok or not p),"nesting/status")
            for domain in MASK:
                z=s[domain]
                require(z["disc_full"]<=z["point_full"],"disc without point")
                require(z["reason"] in ("","empty","missing","edge") and
                        (z["reason"]=="")==z["disc_full"],"support reason")
                if z["disc_full"]:
                    require(number(z["clearance_m"]) and z["clearance_m"]>2.5,"disc clearance")
        require(type(pos["frames"]) is int and len(local)==pos["frames"] and not frames&local,"frames")
        frames |= local
        require(type(pos["same_edges"]) is int and pos["same_edges"]==len(r["same_edges"]),"edge count")
        has_edge=set()
        for e in r["same_edges"]:
            a,b,d=e["key_a"],e["key_b"],e["inv_weight"]
            require(a in keys and b in keys and a<b and (a,b) not in seen and
                    spots[a]["record"]==spots[b]["record"],"original same-frame pair")
            require(type(d) is int and d>0 and type(e["bin15"]) is int and 0<=e["bin15"]<12,"edge type")
            seen.add((a,b))
            has_edge.add((o,spots[a]["record"]))
            edges.append((o,w,a,b,d,e["bin15"]))
            mass[o]+=F(1,d)
        require(has_edge==local,"frame without same-frame edge")
    require(len(frames)==1015 and len(spots)==3148 and len(edges)==4202,"population")
    require(all(mass[o]==F(1,16) for o in ORBIT),"orbit weights")
    if expected_edges is not None:
        require(Counter(edges)==Counter(map(tuple,expected_edges)),"external edge inventory")
    if order is not None:
        original=list(map(tuple,order))
        require(Counter(original)==Counter(seq),"external point identities")
        groups={w:[] for w in sites}
        for w,k in original:
            groups[w].append(k)
        require(all(groups[r["binding"]["position"]["site"]]==r["binding"]["position"]["point_keys"]
                    for r in rows),"external point order")
        seq=original
    return spots,seq,edges


def reference(records,seq,spots):
    require(type(records) is list,"relative list")
    ranges={}
    refs={}
    for r,(w,k) in zip(records,seq,strict=True):
        require(set(r)=={"window","local_id","relative_mm","reason"} and
                (r["window"],r["local_id"])==(w,k),"relative order")
        v,why=r["relative_mm"],r["reason"]
        if not spots[k]["fixed"]["point_full"]:
            require(v is None and why=="prediction_missing","eligibility")
        elif v is None:
            require(why in ("radius_missing","radius_nonpositive"),"absence")
        else:
            require(type(v) is int and why=="","relative unit")
            require(w in ranges or v==0,"first valid origin")
            l,u=ranges.get(w,(0,0))
            ranges[w]=min(l,v),max(u,v)
            # Positive signed int32 endpoints must share one origin.
            require(ranges[w][1]-ranges[w][0]<=2**31-2,"impossible relative span")
        refs[k]=v
    return refs


def decide(amounts,masses):
    """Per-orbit values use the original global masses, never conditional means."""
    require(len(amounts)==len(masses)==16 and all(type(x) in (int,F) for x in (*amounts,*masses)),
            "16 exact contributions")
    require(all(0<=x<=F(1,16) for x in masses) and
            all(abs(y)<=5*x for x,y in zip(masses,amounts)),"invalid contribution")
    g=sum(amounts,F())
    coverage=sum(masses,F())
    loo=[(g-q)*F(16,15) for q in amounts]
    complete=coverage>=F(1,2) and all(masses)
    return dict(net_m=g,coverage=coverage,orbits=sum(x>0 for x in masses),
                orbit_gain_m=[x*16 for x in amounts],orbit_coverage=[x*16 for x in masses],
                leave_one_m=loo,passes=complete and g>THRESHOLD and min(loo)>0,
                reverse_passes=complete and g<-THRESHOLD and max(loo)<0,
                potential_low_m=g-5*(1-coverage),potential_high_m=g+5*(1-coverage))


def cross_domain(spots):
    """Diagnostic only. Journal differences without asserting a rounding tolerance."""
    counts={}
    for left,right in (("common","common6"),("common6","fixed"),("common","fixed")):
        n,bad,mx=0,0,None
        for s in spots.values():
            if not s[left]["disc_full"]:
                continue
            for a,b in zip(s[left]["disc_m"],s[right]["disc_m"]):
                n+=1
                bad+=int(a!=b)
                diff=abs(F(a)-F(b)) if a!=b else F()
                if mx is None or diff>mx:
                    mx=diff
        counts[left+"/"+right]=dict(components=n,different=bad,max_abs_m=mx)
    return counts


def recount(rows,records,*,extension,decimal=False,order=None,expected_edges=None):
    """Independent decision audit of decoded, already signed-off public rows.

    Alternate decimal interpretation uses the canonical shortest JSON rendering.
    Expected edge tuples are (orbit,site,a,b,weight_denominator,bin15).
    """
    require(type(extension) is bool and type(decimal) is bool,"explicit booleans")
    spots,seq,edges=collect(rows,order,expected_edges)
    refs=reference(records,seq,spots)
    caster=(lambda x:F(str(x))) if decimal else F
    reports={}
    tally={}
    for domain,n in (("common6",6),("common",10)):
        known=Counter()
        predicted=available=0
        prediction_mass=F()
        # Reduce a constant default service charge by saved cost on known edges.
        credit={name:Counter() for name in METHOD[:n]}
        for o,w,a,b,d,sector in edges:
            left,right=spots[a][domain],spots[b][domain]
            if not (left["disc_full"] and right["disc_full"]):
                continue
            predicted+=1
            prediction_mass+=F(1,d)
            if refs[a] is None or refs[b] is None:
                continue
            known[o]+=F(1,d)
            available+=1
            laser=F(refs[b]-refs[a],1000)
            for name,u,v in zip(METHOD[:n],left["disc_m"],right["disc_m"],strict=True):
                err=abs(caster(v)-caster(u)-laser)
                credit[name][o]+=max(F(),5-err)/d
        risks={name:5-sum(by.values(),F()) for name,by in credit.items()}
        tally[domain]=dict(original=4202,predicted=predicted,prediction_mass=prediction_mass,
                           available=available,available_mass=sum(known.values(),F()),service5=risks)
        for mask,cmp,cand in PAIRS:
            if mask!=domain:
                continue
            result=decide([credit[cand][o]-credit[cmp][o] for o in ORBIT],[known[o] for o in ORBIT])
            require(result["net_m"]==risks[cmp]-risks[cand],"sign")
            reports[cmp+"_vs_"+cand]=result
    flags={k:r["passes"] for k,r in reports.items() if k!="prior_vs_gs"}
    lost={k:tally["common6"][k]-tally["common"][k] for k in
          ("available","predicted","prediction_mass","available_mass")}
    lost["predicted_mass"]=lost.pop("prediction_mass")
    return dict(primary=reports["prior_vs_gs"],pairs=reports,domains=tally,loss_to_common=lost,
                orbits=ORBIT,decimal=decimal,disc_overlap=cross_domain(spots),
                checked_external_order=order is not None,
                checked_external_edges=expected_edges is not None,
                secondary=dict(flags=flags,extension=extension,all_pass=extension and all(flags.values())))


def relative_table(raw,pin,fmt):
    if fmt=="json":
        return unpack(raw,pin,canonical=False)
    require(fmt=="csv" and type(raw) is bytes and digest(raw)==pin,"relative CSV digest")
    reader=csv.DictReader(StringIO(raw.decode("utf-8-sig"),newline=""),strict=True)
    require(reader.fieldnames==["window","local_id","relative_mm","reason"],"relative CSV fields")
    data=[]
    for r in reader:
        v=r["relative_mm"]
        require(None not in r and None not in r.values() and
                (v=="" or re.fullmatch(r"0|-?[1-9][0-9]*",v)),"relative CSV millimeters")
        data.append(dict(r,relative_mm=None if not v else int(v)))
    return data


def score_seal(files,relative_bytes,*,prediction_sha256,job_sha256,relative_sha256,
               extension,order=None,expected_edges=None,decimal=False,fmt="json"):
    rows=read_seal(files,prediction_sha256=prediction_sha256,job_sha256=job_sha256)
    records=relative_table(relative_bytes,relative_sha256,fmt)
    return recount(rows,records,extension=extension,order=order,expected_edges=expected_edges,decimal=decimal)


def rehearse(rows,*,order=None,expected_edges=None):
    """Receipt-only support rehearsal. Never receive a reference, status or extension."""
    if order is not None:
        order=list(order)
    if expected_edges is not None:
        expected_edges=list(expected_edges)
    spots,seq,_=collect(rows,order,expected_edges)
    out={}
    for take in (False,True):
        rec=[]
        for w,k in seq:
            eligible=spots[k]["fixed"]["point_full"]
            valid=take and eligible
            why="" if valid else "radius_missing" if eligible else "prediction_missing"
            rec.append(dict(window=w,local_id=k,reason=why,relative_mm=0 if valid else None))
        r=recount(rows,rec,extension=False,order=order,expected_edges=expected_edges)
        tag="artificial_all_eligible" if take else "artificial_empty"
        out[tag]={}
        for d,stats in r["domains"].items():
            require(stats["available"]==(stats["predicted"] if take else 0),"support simulation")
            out[tag][d]={k:v for k,v in stats.items() if k!="service5"}
    return out
