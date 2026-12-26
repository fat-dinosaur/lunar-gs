"""Invented full-size E014 tables. No filesystem access. All observations are synthetic."""
from collections import Counter
from itertools import combinations, product
from math import nextafter, inf
from recount import binding,wire,digest,IDS,METHOD,MASK,SCHEMA,ORBIT

JOB={"id":"R046_ONLY","case":"invented"}
JOB_SHA=digest(wire(JOB))
PLACEHOLDER="0"*64


def metadata():
    # 548 doublets (16 designated), 116 triplets, 51 four-beam, 300 five-beam.
    sizes=iter([5]*300+[4]*51+[3]*116+[2]*532)
    serial=Counter()
    tables={"centers":[],"spots":[],"edges":[]}
    same=[]
    cross=[]
    for j,key in enumerate(IDS):
        o=ORBIT[j%16]
        w="fake"+key
        frames=[2] if j<16 else [next(sizes) for _ in range(3 if j<175 else 2)]
        groups=[]
        n=0
        for k in frames:
            serial[o]+=1
            ids=[f"{o}/{serial[o]}/{s}" for s in range(1,k+1)]
            for point in ids:
                tables["spots"].append(dict(window=w,local_id=point))
            same.extend((o,w,a,b,j<16) for a,b in combinations(ids,2))
            n+=k*(k-1)//2
            groups.append(ids)
        for g,h in combinations(groups,2):
            cross.extend((o,w,a,b,False) for a,b in product(g,h))
        tables["centers"].append(dict(window=w,orbit=o,frames=len(frames),same=n))
    assert next(sizes,None) is None and len(same)==4202 and len(cross)>=6547
    for kind,edges in (("same",same),("cross",cross[:6547])):
        weights=Counter(o for o,w,a,b,chosen in edges if not chosen)
        assert len(weights)==16
        for o,w,a,b,chosen in edges:
            den=(32 if chosen else 32*weights[o]) if kind=="same" else 16*weights[o]
            tables["edges"].append(dict(kind=kind,window=w,a=a,b=b,
                                        weight_denominator=den,bin15=0))
    return tables


def frame(tables):
    order=[(x["window"],x["local_id"]) for x in tables["spots"]]
    edges=[(int(e["a"].split("/")[0]),e["window"],e["a"],e["b"],e["weight_denominator"],e["bin15"])
           for e in tables["edges"] if e["kind"]=="same"]
    return order,edges


def boundary(case,j):
    """Tuple = relative mm, prior, gs, all other comparators, p_gs on endpoint b."""
    if case=="loo":
        if j==0:
            return 0,1.,0.,0.,0.
        if j==1:
            return 240,.5,0.,0.,0.
        if j==2:
            return 115,0.,.25,0.,0.
        return 0,0.,0.,0.,0.
    if case=="tie_secondary":
        return 115,.25,.25,.25,0.
    if case=="tie_reverse":
        return 115,0.,.25,0.,0.
    if case in ("tie","lower","higher"):
        p={"tie":.25,"lower":nextafter(.25,-inf),"higher":nextafter(.25,inf)}[case]
        return 115,p,0.,0.,0.
    if case=="cap":
        return 0,6.,20.,6.,20.
    if case=="reverse":
        return 0,0.,.25,.25,0.
    if case=="decimal":
        return 0,.02,0.,0.,0.
    return 0,.25,.125,.25,0.


def packet(case,tables):
    points={c["window"]:[] for c in tables["centers"]}
    edges={w:[] for w in points}
    for s in tables["spots"]:
        points[s["window"]].append(s["local_id"])
    for e in tables["edges"]:
        if e["kind"]=="same":
            edges[e["window"]].append(dict(key_a=e["a"],key_b=e["b"],bin15=e["bin15"],
                                           inv_weight=e["weight_denominator"],baseline_m=32.))
    rows,records=[],[]
    serial=0
    for j,(c,key) in enumerate(zip(tables["centers"],IDS,strict=True)):
        w=c["window"]
        p=dict(key=key,site=w,orbit=c["orbit"],frames=c["frames"],lon_E=0.,lat_N=0.,
               point_keys=points[w],same_edges=c["same"])
        b=binding(p,JOB_SHA)
        ok=case!="no_prediction"
        spots=[]
        origin=None
        for k,point in enumerate(points[w]):
            serial+=1
            _,epoch,spot=map(int,point.split("/"))
            mm,p0,g,h,new=boundary(case,j) if k else (0,0.,0.,0.,0.)
            if case in ("full","no_reference","arbitrary","lost_orbit"):
                mm,p0,g,h,new=(100*k,.35*k,.225*k,.35*k,.1*k)
            values=[p0 if m=="prior" else g if m=="gs" else new if m=="p_gs" else h
                    for m in METHOD]
            hit=ok and (j<16 or case in ("full","no_reference","arbitrary","lost_orbit"))
            fixed=disc=six=ten=hit
            if case=="arbitrary":
                fixed=serial%13!=0
                disc=fixed and serial%17!=0
                six=disc and serial%11!=0
                ten=six and serial%7!=0
            if case=="only_point":
                disc=six=ten=False
            if case=="six_only" or (case=="drop_one" and j==2 and k==0):
                ten=False
            valid=fixed and case!="no_reference" and not (
                (case=="arbitrary" and serial%5==0) or
                (case=="lost_orbit" and c["orbit"]==ORBIT[-1]))
            if valid and origin is None:
                origin=mm
            why="" if valid else ("prediction_missing" if not fixed else
                                  "radius_missing" if serial%2 else "radius_nonpositive")
            records.append(dict(window=w,local_id=point,relative_mm=mm-origin if valid else None,reason=why))
            s=dict(key=point,record=epoch,spot=spot,lon_E=0.,lat_N=0.,es_m=[0.,0.])
            for domain,has,n in (("common",ten,10),("common6",six,6),("fixed",disc,10)):
                # Point can be available on the same support where a disc was rejected.
                s[domain]=dict(point_full=fixed,disc_full=has,
                               point_m=list(values[:n]) if fixed else [None]*n,
                               disc_m=list(values[:n]) if has else [None]*n,
                               reason="" if has else "edge" if ok else "empty",
                               clearance_m=(3. if has else 1. if fixed else 0.) if ok else None)
            s["pressure"]={r:dict(slice=sl,box_full=False,circle_full=False,nodes_full=int(ten),
                                  interpolation_m=None,numerical_m=None)
                           for r,sl in (("3",[4,13]),("6",[0,17]))}
            spots.append(s)
        center={d:dict(n=8000 if ok else 0,fraction=(8000 if ok else 0)/16641,
                       point_m=[None]*(6 if d=="common6" else 10),disc_m=[None]*(6 if d=="common6" else 10))
                for d in MASK}
        rows.append(dict(binding=b,signature=digest(wire(b)),spots=spots,center=center,
                         same_edges=edges[w],result=dict(status="ok" if ok else "synthetic_reject"),
                         files={s:dict(sha256=PLACEHOLDER,arrays={}) for s in ("maps.npz","pressure.npz")},
                         projected_images_sha256=PLACEHOLDER if ok else None))
    return rows,records


def seal(rows):
    files={}
    entries=[]
    for key,r in zip(IDS,rows,strict=True):
        raw=wire(r)
        files[key+".json"]=raw
        entries.append(dict(key=key,site=r["binding"]["position"]["site"],
                            receipt_sha256=digest(raw),status=r["result"]["status"]))
    files["prediction.json"]=wire(dict(schema=SCHEMA,job=JOB,job_sha256=JOB_SHA,records=entries))
    return files,digest(files["prediction.json"])
