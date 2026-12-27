"""R171. No image I/O. Run offline from the repository containing the pinned A kernels."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
POOL = Path("local/repeat_geometry")
PIDS = ("M188670665RC", "M188684964RC")
R = 1737400.
FRAME = "MOON_ME_DE421"
IK = {"ADDITIONAL_PREROLL":1024., "CONSTANT_TIME_OFFSET":0.,
      "ADDITIVE_LINE_ERROR":0., "MULTIPLI_LINE_ERROR":.0045}
BUS = "bus_2012101.bc"
CK = "lrolc_2012091_2012122_v04.bc"
SPK = "lrorg_2012076_2012169_v01.bsp"
COMMON = ("naif0012.tls", "lro_clkcor_2026259_v00.tsc", "pck00010.tpc",
          "moon_pa_de421_1900_2050.bpc", "moon_080317.tf", "moon_assoc_me.tf",
          "lro_frames_2014049_v01.tf", "lro_lroc_v20.ti", "de421.bsp")


def check(ok, text):
    if not ok:
        raise ValueError(text)


def prefix(file, n):
    # Only the committed A part of each manifest.
    with file.open("rb", buffering=0) as f:
        return b"".join(f.readline() for _ in range(n)).decode("utf8")


def prepare(sp):
    first = prefix(DATA/"repeat_geometry/kernels.json",113)
    raw = json.loads(first.rstrip().removesuffix(",")+"}}")
    meta = raw["dates"]["2012101"]
    jars = raw["common"]
    check(tuple(jars) == COMMON, "common manifest")
    jars.update({SPK:meta["lrorg"], CK:meta["lrolc"], BUS:meta["lrosc"]["local_ck"]})
    for name,entry in jars.items():
        path = POOL/name
        check(path.resolve() == Path.cwd()/path, "unexpected link")
        with path.open("rb") as f:
            check(hashlib.file_digest(f,"sha256").hexdigest()==entry["sha256"], "kernel "+name)
        sp.furnsh(str(path))
    for key,val in IK.items():
        k = "INS-85610_"+key
        try:
            check(sp.gdpool(k,0,1)[0] == val, "timing conflict")
        except sp.utils.exceptions.NotFoundError:
            sp.pdpool(k,[val])
    # Check the merged file's own daily input name, embedded dates and model description.
    handle = sp.dafopr(str(POOL/CK))
    try:
        n, lines, done = sp.dafec(handle, 4500, 300)
        check(done and n>1384 and "soc31_2012101_2012102_v07.bc" in lines[52], "daily list")
        for i,s in {11:"2026-02-27",1319:"NAC Pointing Correction",1324:"25,000",
                    1329:"0.00078",1330:"0.00128",1382:"2016-07-25",1383:"07"}.items():
            check(s in lines[i-1], "CK comment line "+str(i))
    finally:
        sp.dafcls(handle)
    rows = list(csv.DictReader(io.StringIO(prefix(DATA/"independent27/products.csv",5))))
    labels = {r["pid"]:r for r in rows if r["pid"] in PIDS}
    check(tuple(labels) == PIDS, "A products")
    params = {}
    for pid,r in labels.items():
        params[pid] = dict(FRAME_ID="RIGHT", CROSSTRACK_SUMMING="1",
                           PRODUCT_VERSION_ID=r["product_version"], LINES=r["lines"],
                           LINE_SAMPLES=r["samples"], LINE_EXPOSURE_DURATION=r["line_ms"]+" <ms>",
                           **{"LRO:SPACECRAFT_CLOCK_PREROLL_COUNT":r["clock_pre"]})
    sys.path.insert(0,str(DATA))
    from reiner_orbit.runtime import model
    # This adapter isolates the camera equations, never loading its historical scenes.
    pb = model(sp,params)
    cameras = [pb.NAC(pid) for pid in PIDS]
    timing = []
    for c in cameras:
        check(c.id==-85610 and (c.f,c.pitch,c.bore,c.k)==(701.57,-.007,2496.,1.83e-5),"IK")
        r = labels[c.pid]
        err = [(c.et(line)-sp.scs2e(-85, r["clock_"+tag]))*1e6
               for line,tag in ((-.5,"start"),(52223.5,"stop"))]
        check(max(map(abs,err)) < 150, "SCLK edges")
        timing.append(dict(pid=c.pid,period_us=c.period*1e6,edge_minus_sclk_us=err,
                           rows_per_1ms=.001/c.period,
                           jitter_rows_14_72Hz=[1/(f*c.period) for f in (14,72)]))
    return cameras,timing


def point(e,n,h):
    lon = math.radians(291.2747045)+e/(R*math.cos(math.radians(-50.94)))
    lat = math.radians(-50.8045453)+n/R
    return (R+h)*np.array([math.cos(lat)*math.cos(lon),math.cos(lat)*math.sin(lon),math.sin(lat)])


def unit(a):
    return a/np.linalg.norm(a)


def angle(a,b):
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a,b)),a@b))


def proj(c,p):
    u,v = c.project(p)
    check(min(u-23.5,5023.5-u,v+.5,52223.5-v)>64 and (c.pose(v)[0]-p)@p>0, "support")
    return np.array([u,v])


def info(sp,c,p,h,q):
    o,rot = c.pose(q[1])
    sun = sp.spkpos("SUN",c.et(q[1]),FRAME,"NONE","MOON")[0]*1000.-p
    dist = np.linalg.norm(o-p)
    return dict(alt_km=(np.linalg.norm(o)-R-h)*.001, range_km=.001*dist,
                light_rows=dist/(299792458.*c.period), incidence_deg=angle(sun,p),
                emission_deg=angle(o-p,p), phase_deg=angle(sun,o-p)),sun,rot,dist


def diff(fun,a):
    return (fun(a)-fun(-a))/(2*a)


def one(sp,cams,e,n,h):
    a,b = cams
    p = point(e,n,h)
    qa,qb = [proj(c,p) for c in cams]
    ia,s1,r1,d1 = info(sp,a,p,h,qa)
    ib,s2,r2,d2 = info(sp,b,p,h,qb)
    x,y = a.ray(*qa),b.ray(*qb)

    def path(dh):
        return proj(b,x.intercept(R+h+dh))

    tangent = diff(path,4.)
    normal = unit(np.array([-tangent[1],tangent[0]]))
    if normal[1]<0:
        normal *= -1
    # Shortest signed distance of the skew rays. No new correspondence is estimated.
    def gap(delta):
        z = b.ray(*(qb+delta))
        return (z.center-x.center)@unit(np.cross(x.direction,z.direction))

    def grad(step):
        return np.array([diff(lambda j:gap(j*axis),step) for axis in np.eye(2)])

    g = grad(3.)
    g *= np.sign(g[1])
    scale = np.linalg.norm(g)
    axis = unit(np.cross(x.direction,y.direction))
    if axis@(b.ray(*(qb+[0,1])).intercept(R+h)-p)<0:
        axis *= -1

    # Derivative of signed ray miss distance at coincidence. Cross-axis order
    # follows the local camera frame; the A1 contribution has the opposite sign.
    def angular(rot,ray,length):
        return np.array([axis@np.cross(z,ray.direction)*length*1e-6/scale for z in rot.T])

    w1,w2 = -angular(r1,x,d1),angular(r2,y,d2)
    # Ground shift means a change of the query at A2 alone.
    def shift(de,dn):
        return proj(b,point(e+de,n+dn,h))-qb

    east = shift(2,0)
    north = shift(0,2)
    J = np.column_stack((diff(lambda j:shift(j,0),2.),diff(lambda j:shift(0,j),2.)))
    ground = normal@J
    # Compare angular response with reprojecting a displaced target.
    # +axis active rotation of a ray is equivalent at first order to moving
    # the target by +axis cross LOS, if the aim is a query displacement.
    wcheck = [normal@diff(lambda j:proj(b,p+j*np.cross(z,p-y.center)*1e-6),10.)
              for z in r2.T]
    # Counterfactual only: move each camera's ET earlier by range/c without
    # changing any other term, and transport the first query to the second.
    J1 = np.column_stack([diff(lambda j:proj(a,point(e+j,n,h)),2.),
                          diff(lambda j:proj(a,point(e,n+j,h)),2.)])
    line1 = np.array([0.,ia["light_rows"]])
    line2 = np.array([0.,ib["light_rows"]])
    retarded = normal@(line2-J@np.linalg.solve(J1,line1))
    g_half = grad(1.5)
    out = dict(u1=qa[0], v1=qa[1], u2=qb[0], v2=qb[1], convergence_deg=angle(x.direction,y.direction),
               sun_separation_deg=angle(s1,s2), dU_dh=tangent[0], dV_dh=tangent[1],
               normal_u=normal[0], normal_v=normal[1], gap_m_per_normal_px=scale,
               east2_u=east[0], east2_v=east[1], east2_perp=normal@east,
               north2_u=north[0], north2_v=north[1], north2_perp=normal@north,
               ground_E_px_m=ground[0], ground_N_px_m=ground[1],
               map_m_per_row=np.linalg.norm(np.linalg.inv(J)[:,1]),
               map_m_per_column=np.linalg.norm(np.linalg.inv(J)[:,0]),
               normal_map_m_per_px=1/np.linalg.norm(ground),
               timing2_px_per_ms=-normal[1]*.001/b.period,
               retarded_proxy_px=retarded,
               close_px=np.linalg.norm(path(0)-qb), closure_gap_m=abs(gap(np.zeros(2))),
               diff_tangent_px_m=np.linalg.norm(tangent-diff(path,2.)),
               diff_grad_m_px=np.linalg.norm(g-np.sign(g_half[1])*g_half),
               normal_error=np.linalg.norm(normal-unit(g)), angular_error=max(abs(w2-wcheck)))
    for j,(i,w) in enumerate(((ia,w1),(ib,w2)),1):
        out.update({key+str(j):v for key,v in i.items()})
        out.update({"omega"+str(j)+k:v for k,v in zip("xyz",w)})
    return out


def run(sp):
    check(sp.ktotal("ALL")==0, "fresh process")
    try:
        cams,timing = prepare(sp)
        result = []
        for h in (0,-1000,1000):
            for k in range(-7,8):
                for de,dn in ((0,0),(-64,-64),(-64,64),(64,-64),(64,64)):
                    result.append(dict(k=k,h=h,de=de,dn=dn,**one(sp,cams,de,256*k+dn,h)))
        rows = result[:75:5]
        for i,rec in enumerate(timing,1):
            v = np.array([r["v"+str(i)] for r in rows])
            check(np.all(np.diff(v)>0), "northing order")
            rec.update(span_rows=v[-1]-v[0],span_seconds=(v[-1]-v[0])*cams[i-1].period,
                       center_spacing_ms=[x(np.diff(v))*cams[i-1].period*1000 for x in (min,max)])
        def summary(rs):
            return {z:[min(r[z] for r in rs),max(r[z] for r in rs)] for z in rs[0]}
        all_span = summary(result)
        for key,limit in dict(close_px=.001,closure_gap_m=.001,diff_tangent_px_m=.001,
                              diff_grad_m_px=.001,normal_error=.001,angular_error=.001).items():
            check(all_span[key][1]<limit,"geometry "+key)
        check(len(result)==225, "count")
        return dict(timing=timing,points=len(result),centers_0m=rows,range_0m=summary(result[:75]),
                    range_all=all_span,spice=sp.tkvrsn("TOOLKIT"),spiceypy=sp.__version__)
    finally:
        sp.kclear()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    arg = parser.parse_args()
    try:
        import spiceypy as sp
    except ModuleNotFoundError:
        sys.path.append(str(Path("local/pkg/Lib/site-packages").resolve()))
        import spiceypy as sp
        sys.path.pop()
    result = run(sp)
    data = (json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    path = HERE/"geometry.json"
    if arg.record and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    check(path.read_bytes()==data, "summary bytes changed")
    print(result["points"],"PASS",hashlib.sha256(data).hexdigest())
