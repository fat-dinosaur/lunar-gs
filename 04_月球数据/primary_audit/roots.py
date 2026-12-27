"""Original line roots at preselected critical queries. Only the A pair is loaded."""
import argparse
import json
import math

import numpy as np
from origin import HERE, PIDS, SHIFT, check, sources, camera_api
from replay import blocks_for, save
from metrics import points, lookup, measure, C, T


def physical(e,n,h):
    """Independent coordinate construction using the registered cylindrical origin."""
    lat = math.radians(-50.8045453) + n/1737400.
    lon = math.radians(291.2747045) + e/(1737400.*math.cos(math.radians(-50.94)))
    c = np.cos(lat)
    return (1737400.+h)*np.column_stack([c*np.cos(lon),c*np.sin(lon),np.sin(lat)])


def audit_camera(cam, block, k, delta, h):
    raw = cam._exact
    check(raw is not None and raw.pid == cam.pid and raw.frame=="LRO_LROCNACR", "not raw A")
    e,n = points(k,delta)
    p = physical(e,n,h)
    x = cam.project(e,n,h,min_margin=64.)
    # pair.project by itself is NOT a comparison with the original camera.
    u,v = np.array([raw.project(pt) for pt in p]).T
    check(all((raw.pose(line)[0]-pt)@pt > 0 for line,pt in zip(v,p)), "far hemisphere")
    clearance = np.minimum.reduce([u-23.5,5023.5-u,v+.5,52223.5-v])
    check(np.all(x.valid & (x.margin>64.01) & (clearance>=64.)), "support")
    y = lookup(block,u[None,:],v[None,:])
    fast = lookup(block,x.sample[None,:],x.line[None,:])
    return y, fast, [float(abs(u-x.sample).max()),float(abs(v-x.line).max()),
                     float(abs(y[0]-fast[0]).max()),float(clearance.min())]


def point_check(cams,blocks,k,name,point):
    h = point["m"]
    a,b = [audit_camera(cams[pid],blocks[i],k,delta,h)
           for i,(pid,delta) in enumerate(zip(PIDS,((0,0),SHIFT[name])))]
    raw = measure(a[0],b[0])
    fast = measure(a[1],b[1])
    check(np.max(abs(fast["corr"][0]-point["corr"])) < 1e-9 and
          np.max(abs(fast["contrast"][0]-point["rms_min"])) < 1e-9, "different nominal point")
    check((point["score"] is None) == (not np.isfinite(fast["score"][0])), "support disagreement")
    ok = bool(raw["contrast"].min() >= C)
    return dict(k=k,scenario=name,m=h,raw_corr=raw["corr"][0].tolist(),
                raw_min_rms=raw["contrast"][0].tolist(),raw_ok=ok,
                fast_ok=bool(point["score"] is not None),
                meets=bool(ok and raw["corr"].min()>=T),
                max_corr_delta=float(abs(raw["corr"]-fast["corr"]).max()),
                max_rms_delta=float(abs(raw["contrast"]-fast["contrast"]).max()),
                max_exchange=float(raw["swap"].max()),a=a[2],b=b[2])


def run():
    base=json.loads((HERE/"replay.json").read_text("utf-8"))
    data, identity = sources()
    check(identity==base["identity"],"image changed")
    out=[]
    with camera_api().pair("primary","A") as cams:
        check(tuple(cams)==PIDS, "bad pair")
        for k in range(-7,8):
            blocks=blocks_for(k,data,base["quality"])
            for r in base["curves"]:
                if r["k"]!=k:
                    continue
                check(not r["adaptive"]["hits"] and not r["mid_hits"], "investigate new witness before summary")
                selected = {key:r[key] for key in ("best","risk","mid_best")}
                if r["adaptive"]["best"] is not None:
                    selected["adaptive"]=r["adaptive"]["best"]
                for h in sorted({v["m"] for v in selected.values()}):
                    roles=[key for key,v in selected.items() if v["m"]==h]
                    point=point_check(cams,blocks,k,r["scenario"],selected[roles[0]])
                    point["roles"]=roles
                    out.append(point)
            del blocks
            print(k,len(out),max(x["max_corr_delta"] for x in out),flush=True)
    check(sum(len(row["roles"]) for row in out)>=225,"incomplete")
    return dict(components=["max_abs_sample_px","max_abs_line_px","max_abs_IF","min_margin_px"],
                points=out)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    save("roots.json", run(), parser.parse_args().record)
