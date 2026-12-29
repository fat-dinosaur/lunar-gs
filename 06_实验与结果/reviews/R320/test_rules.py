"""Blind-stage boundary tests. No challenge file or model is opened."""
import numpy as np, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score import pack, table, decision, recount, LABELS
shape=(56,104)
d={name:np.full(shape,4.) for name in LABELS}
v,u=np.indices(shape)
d["xyz"]=np.stack((u/4.,v/4.,np.ones(shape)*10.),-1)[...,None,:]
d["eye"]=np.zeros(shape)
d["cov"]=np.broadcast_to(np.eye(3),(*shape,1,3,3))
cal=dict(f=40.,b=1.,cx=0.,cy=0.)
r={"disparity":np.ones(shape)*4.}
for i,e in enumerate((.5,.50001,1,1.01)):
    r["disparity"][4,20+i] += e
for mode in (0,1,2):
    if mode:
        r.update(visible=np.zeros((2,*shape),bool),edge=np.zeros(shape,bool))
    if mode==2:r["visible"][0,4,20:24]=1
    row=pack(d,cal,r)
    idx={s["area"]+"_"+s["arm"]:s for s in table("a",[row])}
    for x in recount(d,cal,r):
        for key,y in x.items():
            z=idx[x["area"]+"_"+x["arm"]][key]
            assert y==z or abs(y-z)<1e-12
    base=idx["all_main"]
    assert base["n"]==3264 and base["fine_n"]==3261 and base["bad"]==1
    a,k,res=decision(list(idx.values())+list(table("pool",[row])),["a"])
    assert a[0]["protect"] and res is None
    assert a[0]["correction"]==(True if mode==2 else None)
print("synthetic thresholds and unavailable-region test passed")
# Make a valid R286 layout. Separate gate arithmetic from scene-generation checks.
ids = ["a","b","c","d"]
sample = list(table("a",[row]))
rows = [dict(x,scene=i) for x in sample for i in (*ids,"pool")]
for x in rows:
    if x["area"] == "one" and x["scene"] in ("c","d"):
        x["mae_px"] = None
        continue
    if x["area"] == "all":
        x.update(fine_px=0., mae_px=.2, bad=2, fine_bad=1)
        if x["arm"] == "main":
            x.update(fine_px=.02)
        if x["arm"] == "point":
            x.update(fine_px=.02)
        if x["arm"] == "witness":
            x.update(bad=1, mae_px=.1)
    if x["area"] == "one":
        x.update(mae_px=1.,bad=1)
        if x["arm"] == "witness":
            x.update(mae_px=.9)
        if x["arm"] in ("main","reverse"):
            x.update(mae_px=.95)
a,k,res = decision(rows,ids)
assert res is True and a[0]["integration"] and a[0]["joint"] and not a[0]["transfer"]
for x in rows:
    if x["arm"]=="main" and x["area"]=="all" and x["scene"]=="pool":
        x["fine_px"] = np.nextafter(.02, 1.).item()
a,k,res = decision(rows,ids)
assert not a[0]["protect"] and not a[0]["joint"] and not a[0]["integration"]
print("unrounded equality and positive-layout tests passed")
