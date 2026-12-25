"""独立射线、虚拟目标、受控失配和与固定源模型的交叉检查。"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import camera as c
from camera import HERE, ME, N, PA, PIDS, R, check, np

norm = np.linalg.norm
MODES = ("base","xml","preroll_utc","start_utc_edge","start_sclk_edge",
         "start_sclk_center","stop_sclk_center","no_half","no_rate_correction","no_preroll",
         "as_pa","mid_thermal","other_thermal","no_one","reverse_y","no_distortion")


def intersect(ray, radius=R):
    p,u = ray
    # 垂足与球面半弦长。返回视线正向遇到的近侧交点。
    s = -np.dot(p,u)
    half2 = radius**2 - norm(p+s*u)**2
    check(half2>=0 and s>np.sqrt(half2),"无近侧交点")
    return p+(s-np.sqrt(half2))*u


def stereo(a,b):
    p,u = a
    q,v = b
    h = np.cross(u,v)
    check(norm(h)>1e-5,"近平行")
    depths = [np.cross(q-p,d)@h/(h@h) for d in (v,u)]
    check(min(depths)>0,"后向")
    x,y = p+depths[0]*u,q+depths[1]*v
    return (x+y)/2, norm(x-y), np.degrees(np.arctan2(norm(h),u@v))


def basis(point):
    up = point/norm(point)
    east = np.cross([0.,0.,1.],up)
    east /= norm(east)
    return np.stack([east,np.cross(up,east),up])


def center(plan,key,east=0,north=0,h=0):
    lon,lat = np.radians(plan[key+"_lon_lat_deg"])
    phi = np.radians(plan["center_lon_lat_deg"][1])
    return c.sp.latrec(R+h,lon+east/(R*np.cos(phi)),lat+north/R)


def locations(plan):
    for h in plan["probe_heights_m"]:
        for key in ("center","overlap_probe"):
            yield key,h,center(plan,key,h=h)
        for w in plan["fixed_halfwidths_m"]:
            for x,y in ((w,w),(w,-w),(-w,w),(-w,-w)):
                yield f"E{x}_N{y}",h,center(plan,"overlap_probe",x,y,h)


def coverage(model,files):
    sp = c.sp
    lo,hi = model.et(-.5),model.et(N-.5)
    info = {}
    for name in files:
        ck = name.endswith(".bc")
        if not ck and not name.endswith(".bsp"):
            continue
        candidates = {-85000,-85600} if ck else {-85}
        for obj in candidates & set(sp.ckobj(name) if ck else sp.spkobj(name)):
            w = sp.ckcov(name,obj,False,"INTERVAL",0.,"TDB") if ck else sp.spkcov(name,obj)
            intervals = [(a,b) for a,b in zip(list(w)[::2],list(w)[1::2]) if a<=lo<=hi<=b]
            check(len(intervals)==1 and str(obj) not in info,"全行覆盖失败或多文件覆盖")
            a,b = intervals[0]
            segs = []
            handle = sp.dafopr(name)
            try:
                sp.dafbfs(handle)
                while sp.daffna():
                    times, ids = sp.dafus(sp.dafgs(),2,6)
                    if ids[0] != obj:
                        continue
                    start,end = [sp.sct2e(-85,v) for v in times] if ck else times
                    if start <= hi and lo <= end:
                        segs.append(dict(reference=int(ids[1]),kind=int(ids[2] if ck else ids[3]),
                                         before_s=lo-start,after_s=end-hi))
            finally:
                sp.dafcls(handle)
            check(segs and all(s["reference"] == {-85:301,-85000:1,-85600:-85000}[obj]
                               for s in segs),"原生参考体或坐标系不同")
            info[str(obj)] = dict(kernel=Path(name).name,interval_margin_s=min(lo-a,b-hi),segments=segs)
    check(set(info)=={"-85","-85000","-85600"},"遗漏姿轨")
    return info


def traits(m):
    sp = c.sp
    a,b = (m.pose(line) for line in (0,N-1))
    changes = []
    arcsec = 180*3600/np.pi
    for line in np.linspace(0,N-1,17):
        t=m.et(line)
        bus,sensor = c.attitude(t)
        changes.append(sp.raxisa(sensor@m.frozen.T)[1]*arcsec)
    frozen_displacement = [norm(intersect(m.ray(s,l))-intersect(m.ray(s,l,"mid_thermal")))
                           for l in np.linspace(0,N-1,17) for s in (40,2547,5039)]
    return dict(max_mid_delta_arcsec=max(changes),first_to_last_m=norm(b[0]-a[0]),
                max_mid_fixed_surface_m=max(frozen_displacement),
                other_mid_delta_arcsec=sp.raxisa(m.frozen@m.other.T)[1]*arcsec,
                sample_0_y_mm=-m.y[1]*(m.bore-1),
                edges_inverse_ik_shift_px=[(s+1-m.bore)*(m.y[1]*m.inv[2]-1) for s in (40,5039)])


def cross(plan,solution,models,src,meta):
    sp=c.sp
    ref=c.reference(src,meta)
    lines = np.unique(np.r_[[-.5,0,N-1,N-.5],np.linspace(0,N-1,17)])
    maxima = {}
    def record(k,x):
        maxima[k] = max(maxima.get(k,0.),float(x))
    for pid,m in models.items():
        r = ref[pid]
        check(m.f==r.f and m.k==r.k and m.bore==r.bore,"焦面标量不同")
        for l in lines:
            t = m.et(l)
            p,rot=m.pose(l)
            record("clock_s",abs(t-r.et(l)))
            record("rotation_same_et",np.max(abs(rot-sp.pxform("LRO_LROCNACL",ME,t))))
            record("position_same_et_m",norm(p-1000*sp.spkpos("-85",t,ME,"NONE","MOON")[0]))
            for s in (40,2547,5039):
                d=m.camera_vector(s)
                xyz=intersect((p,rot@d))
                direct = sp.sincpt("ELLIPSOID","MOON",t,ME,"NONE","-85","LRO_LROCNACL",d)[0]*1000
                record("sincpt_m",norm(xyz-direct))
                if 0<=l<=N-1:
                    record("main_intercept_m",norm(xyz-r.ray(s,l).intercept(R)))
                    rec=m.project(xyz)
                    check(rec is not None,"回投无根")
                    record("roundtrip_px",np.max(abs(np.subtract(rec,[s,l]))))
    rows = []
    for key,h,point in locations(plan):
        rays = []
        row=dict(solution=solution,location=key,height_m=h)
        for i,(pid,m) in enumerate(models.items(),1):
            uv=m.project(point)
            try:
                uv0=ref[pid].project(point)
            except ValueError:
                uv0=None
            check((uv is None)==(uv0 is None),"行解存在性不同")
            ok=False
            err=None
            if uv is not None:
                s,l=uv
                ray=m.ray(s,l)
                ok=39.5<=s<5039.5 and -.5<=l<N-.5 and (ray[0]-point)@point>0
                check(bool(ok)==bool(ref[pid].inside(*uv0) and (ray[0]-point)@point>0),"有效性不同")
                err=np.max(abs(np.subtract(uv,uv0)))
                record("vs_main_px",err)
                if ok:
                    rays.append(ray)
                    record("ground_m",norm(intersect(ray,R+h)-point))
            row.update({f"s{i}":uv[0] if uv else None,f"l{i}":uv[1] if uv else None,
                        f"ok{i}":int(ok),f"maxdiff{i}_px":err})
        gap=angle=closure=None
        if len(rays)==2:
            estimate,gap,angle=stereo(*rays)
            closure=norm(estimate-point)
            record("closure_m",closure)
        row.update(gap_m=gap,angle_deg=angle,closure_m=closure)
        rows.append(row)
    limits=plan["conditions"]
    thresholds={"rotation_same_et":limits["attitude_max_element_diff"],
                "sincpt_m":limits["max_sincpt_m"],"roundtrip_px":limits["max_roundtrip_px"],
                "vs_main_px":limits["max_roundtrip_px"],"closure_m":limits["max_synthetic_closure_m"]}
    return rows,dict(maxima=maxima,thresholds=thresholds,
                     passed={k:maxima[k]<=v for k,v in thresholds.items()},
                     rays_per_scene=len(lines)*3,n_targets=len(rows),
                     both=sum(r["ok1"]*r["ok2"] for r in rows))


def diagnostic(mode,applies,point,models,pix,original=None):
    b=basis(point)
    rays=[]
    result=dict(mode=mode,apply=applies)
    for i,(m,(s,l)) in enumerate(zip(models.values(),pix),1):
        variant=mode if applies in ("both",str(i)) else "base"
        ray=(original[i-1] if original is not None and variant=="base"
             else m.ray(s,l,variant))
        rays.append(ray)
        xyz=intersect(ray)
        result.update({f"dt{i}_ms":(m.et(l,variant)-m.et(l))*1000,
                       f"ground{i}_m":norm(xyz-point)})
    x,gap,angle=stereo(*rays)
    east,north,up=b@(x-point)
    result.update(gap_m=gap,angle_deg=angle,east_m=east,north_m=north,up_m=up,
                  radial_m=norm(x)-R,error3d_m=norm(x-point))
    return result


def probe(point,models,pix):
    sp=c.sp
    p,q = [m.pose(l)[0] for m,(s,l) in zip(models.values(),pix)]
    e,n,u = basis(point)@(q-p)
    observed=[]
    for m,(s,l) in zip(models.values(),pix):
        t=m.et(l)
        xyz,rot=m.pose(l)
        ray=m.camera_vector(s)
        intercepts={}
        for corr in ("NONE","LT","LT+S"):
            v=sp.sincpt("ELLIPSOID","MOON",t,ME,corr,"-85","LRO_LROCNACL",ray)[0]*1000
            intercepts[corr]=norm(v-point)
        left=intersect(m.ray(s-1,l))
        right=intersect(m.ray(s+1,l))
        start=intersect(m.ray(s,l-1))
        end=intersect(m.ray(s,l+1))
        observed.append(dict(sample=s,line=l,utc=sp.et2utc(t,"ISOC",6),
                             slant_m=norm(xyz-point),center_me_m=xyz.tolist(),
                             issue_ik_minus_exact_px=(s+1-m.bore)*(m.y[1]*m.inv[2]-1),
                             sample_enu_m=(basis(point)@(right-left)/2).tolist(),
                             line_enu_m=(basis(point)@(end-start)/2).tolist(),
                             sincpt_to_probe_m=intercepts))
    mid,gap,angle=stereo(*[m.ray(*uv) for m,uv in zip(models.values(),pix)])
    return dict(views=observed,baseline_m=norm(q-p),baseline_enu_m=[e,n,u],
                stereo_angle_deg=angle,gap_m=gap,closure_m=norm(mid-point))


def run(root):
    plan,src,kernels,meta=c.inventory(root)
    sp=c.sp
    result=dict(scope=c.LOCK,spiceypy=sp.__version__,toolkit=sp.tkvrsn("TOOLKIT"))
    point=center(plan,"overlap_probe")
    rows,tests,orbit=[],[],[]
    for solution in ("grail","regular"):
        with c.pool(kernels,solution) as files:
            check(np.allclose(sp.bodvrd("MOON","RADII",3)[1]*1000,R),"月球模型")
            models={s:c.Model(meta[s]) for s in PIDS}
            for m,o in zip(models.values(),reversed(models.values())):
                m.other=o.frozen
            if solution=="grail":
                result["clocks"]={s:m.time for s,m in models.items()}
                result["geometry"]={s:traits(m) for s,m in models.items()}
                result["light_time"]=sp.gcpool("INS-85600_LIGHTTIME_CORRECTION",0,1)[0]
                result["pa_to_me_matrix_error"]=float(np.max(abs(m.pa_to_me-sp.pxform(PA,ME,0))))
                result["alias_error"]=float(np.max(abs(sp.pxform("MOON_ME",ME,0)-np.eye(3))))
                result["mislabel_pa_m"]=norm(m.pa_to_me@point-point)
                fixed=[m.project(point) for m in models.values()]
                check(all(39.5<=s<5039.5 for s,l in fixed),"探针非双景")
                samples=states(models,fixed)
                for mode in MODES:
                    for applies in (("both",) if mode=="base" else ("both","1","2")):
                        tests.append(diagnostic(mode,applies,point,models,fixed))
            else:
                for a,b in zip(samples,states(models,fixed),strict=True):
                    pid,l,t,x,vel=a
                    check((pid,l,t) == b[:3],"同历元位置检查")
                    dx=b[3]-x
                    radial=x/norm(x)
                    cross_track=np.cross(radial,vel)
                    cross_track/=norm(cross_track)
                    along=np.cross(cross_track,radial)
                    orbit.append(dict(pid=pid,line=l,et=t,dr_m=dx@radial,
                                      along_m=dx@along,normal_m=dx@cross_track,
                                      norm_m=norm(dx),dv_m_s=norm(b[4]-vel)))
                for applies in ("both","1","2"):
                    # 先保留两条基准射线，再在完全分开的池中替换指定视图。
                    tests.append(diagnostic("regular",applies,point,models,fixed,base))
            info=dict(coverage={s:coverage(m,files) for s,m in models.items()})
            info["probe"]=probe(point,models,[m.project(point) for m in models.values()])
            group,info["cross"]=cross(plan,solution,models,src,meta)
            rows.extend(group)
            result[solution]=info
            if solution=="grail":
                base=[m.ray(*uv) for m,uv in zip(models.values(),fixed)]
        check(sp.ktotal("ALL")==0,"内核未清空")
    return result,rows,tests,orbit



def states(models,pix):
    """同一 TDB、月心 J2000，按主轨道的瞬时径向、切向和法向投影差向量。"""
    data=[]
    for (pid,m),(_,line) in zip(models.items(),pix):
        for l in sorted([*np.linspace(0,N-1,17),line]):
            t=m.et(l)
            v=c.sp.spkgeo(-85,t,"J2000",301)[0]*1000.
            data.append((pid,l,t,v[:3],v[3:]))
    return data


def encode(d):
    return (json.dumps(d, ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def table(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:format(v,".15g") if isinstance(v,float) else v for k,v in row.items()})
    return f.getvalue().encode()


def artifacts(root):
    d,r,t,o=run(root)
    check(len(r)==260 and len(o)==36 and len(t)==49,"试验计数")
    files={"results.json":encode(d),"points.csv":table(r),"effects.csv":table(t),
           "orbit.csv":table(o)}
    seal=dict(source={p:c.digest(HERE/p) for p in ("scope.md","camera.py","audit.py","tests.py")},
              output={p:hashlib.sha256(data).hexdigest() for p,data in files.items()})
    files["seal.json"]=encode(seal)
    return files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--write",action="store_true",help="仅首次生成，禁止覆盖")
    args=parser.parse_args()
    from tests import test_all
    test_all()
    files=artifacts(args.root.resolve())
    if args.write:
        check(not any((HERE/name).exists() for name in files),"拒绝覆盖")
        for name,data in files.items():
            with (HERE/name).open("xb") as f:
                f.write(data)
    for name,data in files.items():
        check(data==(HERE/name).read_bytes(),name+" 有差异")
    result=json.loads(files["results.json"])
    check(all(all(result[k]["cross"]["passed"].values()) for k in ("grail","regular")),"计划门槛未通过")
    print("R015 核对通过，清单 SHA-256",c.digest(HERE/"seal.json"))


if __name__=="__main__":
    main()
