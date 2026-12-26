"""E020 camera controls, independent CK interpolation, ray/sphere and artificial stereo."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_info

from contract import CACHE, CENTER, FRAME, HERE, PIDS, PLAN, R, check, definitions, digest, locked, reuse
from runtime import esu, jacobian, local, lonlat, pair, project, world
from sites import publish

MODES = (("grail","v02","pds3","v07"), ("regular","v02","pds3","v07"),
         ("grail","v01","pds3","v07"), ("grail","v02","xml","v07"), ("grail","v02","pds3","v06"))


def original_angles(cams,c):
    """Structure of original big-endian CK3 array checked separately by inputs.py."""
    metadata = json.loads((HERE/"segments.json").read_text("utf8"))[cams.bus][PIDS.index(c.pid)]
    name = Path(metadata["url"]).name
    path = CACHE/(name+".array")
    check(digest(path) == metadata["array_sha256"],"source CK array")
    data = np.fromfile(path,dtype=">f8")
    n = metadata["count"]
    t = data[7*n:8*n].astype(float)
    q = data[:7*n].reshape(n,7)[:,[1,2,3,0]].astype(float)
    qerr = float(np.max(np.abs(np.sum(q*q,axis=1)-1)))
    check(qerr<1e-10 or cams.bus=="v01","v02 quaternion norm")
    sp = cams.model.sp
    differences = []
    for line in np.linspace(-.5,c.nl-.5,51):
        ticks = sp.sce2c(-85,c.et(float(line)))
        j = int(np.searchsorted(t,ticks,side="right"))-1
        check(0<=j<n-1, "CK interval")
        a,b = Rotation.from_quat(q[j:j+2])
        f = (ticks-t[j])/(t[j+1]-t[j])
        est = (a*Rotation.from_rotvec(f*(a.inv()*b).as_rotvec())).as_matrix()
        ref = sp.ckgp(-85000,ticks,0.,"J2000")[0]
        differences.append(float(np.max(np.abs(est-ref))))
    return dict(n=len(differences),max_original_rotation_diff=max(differences),
                max_raw_squared_norm_error=qerr)


def camera(cams,c,label):
    sp = cams.model.sp
    m = cams.model.SCENES[c.pid]
    s,l = (c.ns-1)/2,(c.nl-1)/2
    velocity = sp.spkgeo(-85,c.et(l),"J2000",301)[0][3:]
    v = sp.pxform("J2000","LRO_SC_BUS",c.et(l)) @ velocity
    check(label["pid"]==c.pid and m["FRAME_ID"]==label["frame"]=="RIGHT"
          and label["flight"]=="-X" and v[0]<0, "flight or head")
    center = c.ray(s,l).intercept(R)
    ds,dl = [(c.ray(u,w).intercept(R)-center)@esu(center) for u,w in ((s+1,l),(s,l+1))]
    tags = ("START","STOP")
    et = np.array([c.et(-.5),c.et(c.nl-.5)])
    utc = [sp.str2et(m[k+"_TIME"]) for k in tags]
    clock = [sp.scs2e(-85,m["SPACECRAFT_CLOCK_"+k+"_COUNT"]) for k in tags]
    lat,lon,_ = cams.model.geographic(center)
    return dict(product=c.pid,flight=label["flight"],period_us=1e6*c.period,
                utc_first_last=[sp.et2utc(c.et(line),"ISOC",6) for line in (0.,c.nl-1.)],
                edges_minus_utc_tags_ms=((et-utc)*1000).tolist(),
                edges_minus_sclk_tags_ms=((et-clock)*1000).tolist(),
                mid_lon_lat=[lon,lat],ds_esu_m=ds.tolist(),dl_esu_m=dl.tolist(),
                mid_area_m2=float(np.linalg.norm(np.cross(ds,dl))),
                velocity_unit_bus=(v/np.linalg.norm(v)).tolist(),
                intervals=cams.coverage[c.pid],**original_angles(cams,c))


def run(create):
    check(all(r["num_threads"]==1 for r in threadpool_info()), "single thread")
    stations,cameras = locked()
    probe = tuple(float(stations[0][k]) for k in ("lon_e_deg","lat_n_deg"))
    ref = definitions("audit","independent_checks samples synthetic compare", CACHE=CACHE,HERE=HERE,
                      PLAN=dict(PLAN,probe_half_m=[1024,2048]),PIDS=PIDS,CENTER=CENTER,PROBE=probe,
                      esu=esu,jacobian=jacobian,local=local,lonlat=lonlat,project=project,world=world)
    poses = reuse("audit","poses pose_diff",math=math,np=np)
    audit = dict(frame=FRAME,radius_m=R,first_committed=stations[0]["site"],modes={})
    records = []
    for solution,bus,timing,head in MODES:
        name = "_".join((solution,bus,timing,head))
        with pair(solution=solution,bus=bus,timing=timing,head=head) as cams:
            audit["cspice"] = cams.model.sp.tkvrsn("TOOLKIT")
            detail = {pid:camera(cams,cams[pid],label) for pid,label in zip(PIDS,cameras,strict=True)}
            tests = ref.independent_checks(cams)
            rows = ref.synthetic(cams)
            closures = [r["closure_m"] for r in rows if "closure_m" in r]
            check(len(rows)==110 and closures, "empty synthetic stereo")
            tests.update(max_synthetic_closure_m=max(closures), n_double_view=len(closures),
                         max_utc_edge_ms=max(abs(x) for d in detail.values() for x in d["edges_minus_utc_tags_ms"]),
                         max_sclk_edge_ms=max(abs(x) for d in detail.values() for x in d["edges_minus_sclk_tags_ms"]),
                         max_ck_diff=max(d["max_original_rotation_diff"] for d in detail.values()),
                         continuous_coverage=all(set(d)=={"-85","-85000","-85610"} for d in cams.coverage.values()))
            check(tests["max_ck_diff"]<=PLAN["checks"]["max_attitude_diff"],"independent rotation")
            for key,limit in PLAN["checks"].items():
                if key=="max_interpolation_px":
                    continue  # all-site Lines check
                check(tests[key]==limit if key=="continuous_coverage" else tests[key]<=limit, name+" "+key)
            result = audit["modes"][name] = dict(checks=tests,cameras=detail)
            if not records:
                first,baseline = rows,poses.poses(cams)
            else:
                result["versus_main"] = ref.compare(cams,first,rows)
                result["pose_change"] = poses.pose_diff(baseline,poses.poses(cams))
            records.extend(dict(mode=name,**row) for row in rows)
            print(name,tests,result.get("versus_main",{}),flush=True)
    f = io.StringIO()
    w = csv.DictWriter(f,fieldnames=dict.fromkeys(k for r in records for k in r),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    publish("geometry.json",json.dumps(audit,indent=2,allow_nan=False)+"\n",create)
    publish("geometry_samples.csv",f.getvalue(),create)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    run(p.parse_args().create)
