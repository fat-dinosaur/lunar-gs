"""几何交叉。有限高度真移动由重新投影再反解整正平面取得。"""
from sources import check, np, cam

norm=lambda x:np.linalg.norm(x,axis=-1)
DZ=(-60.,-30.,-2.5,-2.,2.,2.5,30.,60.)
TILTS=((0.,0.),(.5,0.),(-.5,0.),(.3,-.4),(-.3,.4),(.79,0.),(-.79,0.),(0.,.79))


def project(view,q,h):
    return np.stack(view.project(view.grid.radial(q[...,0],q[...,1]),h,diagnostics=True),-1)


def plane(q,c):
    return c[0]+q@c[1:]


def jacobian(view,q,c):
    # 不依赖被审代码的网格差分。直接扰动图面坐标，分母是图面米。
    axis=[]
    for d in np.eye(2)*.25:
        plus,minus=q+d,q-d
        axis.append((project(view,plus,plane(plus,c))-project(view,minus,plane(minus,c)))/.5)
    return np.stack(axis,-1)


def solve(view,q,c,d,motion,inverse):
    # 找到与三维点对应同一原生像素的平面点，允许超出图面，另记越界。
    target=project(view,q,plane(q,c)+d)
    linear=q+motion*d[...,None]
    pos=linear
    for _ in range(7):
        error=project(view,pos,plane(pos,c))-target
        if pos is linear:
            initial=norm(error)
        if np.max(norm(error))<2e-8:
            break
        pos=pos-np.einsum("...ij,...j->...i",inverse,error)
    closure=np.max(norm(project(view,pos,plane(pos,c))-target))
    check(closure<1e-6,"有限位移反解失败")
    return target,pos,linear,initial,closure


def summary(views,grid,motion,c,delta,key,kind):
    d=np.broadcast_to(delta,grid.shape[:-1])
    errors,centers,admit,rows=[],[],[],[]
    for i,v in enumerate(views):
        j=jacobian(v,grid,c)
        g=motion[i]
        target,pos,linear,raw,closure=solve(v,grid,c,d,g,np.linalg.inv(j))
        err=(linear-pos)/2.
        fixed=(grid+d[...,None]*g[48,48]-pos)/2.
        errors.append(err)
        centers.append(fixed)
        lo,hi=v.sample_span
        science=(target[...,0]>=lo-.5)&(target[...,0]<hi-.5)
        inside=np.all(abs(pos)<=96.+1e-8,axis=-1)
        approx=np.all(abs(linear)<=96.+1e-8,axis=-1)
        admit.append(science & inside)
        rows.append(dict(post=key,case=kind,h=c[0],east_slope=c[1],south_slope=c[2],
                         dz_m=float(np.max(abs(d))) if np.ndim(delta) else delta,
                         view=i+1,science=int(science.sum()),inside=int(inside.sum()),
                         common=int(admit[-1].sum()),linear_in_exact_out=int((approx&~inside).sum()),
                         linear_out_exact_in=int((~approx&inside).sum()),
                         det_min_abs=np.min(abs(np.linalg.det(j))),cond_max=np.max(np.linalg.cond(j)),
                         g_e=g[48,48,0],g_s=g[48,48,1],max_move_px=np.max(norm(pos-grid))/2,
                         max_px=np.max(norm(err)),p95_px=np.percentile(norm(err),95),
                         within_max_px=norm(err)[admit[-1]].max() if admit[-1].any() else None,
                         center_only_max_px=np.max(norm(fixed)),native_max_px=np.max(raw),
                         closure_px=closure))
    shared=admit[0]&admit[1]
    usable=shared.any()
    diff=norm(errors[1]-errors[0])
    for row in rows:
        row.update(both=int(shared.sum()),pair_max_px=diff.max(),
                   pair_within_max_px=diff[shared].max() if usable else None,
                   pair_p95_px=np.percentile(diff[shared],95) if usable else None,
                   pair_gt001=int((shared&(diff>.01)).sum()),pair_gt01=int((shared&(diff>.1)).sum()),
                   pair_gt05=int((shared&(diff>.5)).sum()),
                   pair_center_max_px=norm(centers[1]-centers[0])[shared].max() if usable else None)
    return rows


def spots(n,views,independent):
    """离散高程、边角和分数行，与逐时刻独立计算比。"""
    report=[]
    for i,(v,model) in enumerate(zip(views,independent)):
        g=v.grid
        for h in (-8000.,0.,8000.):
            ds=[]
            for e,s in [(0.,0.),(-96.,-96.),(-96.,96.),(96.,-96.),(96.,96.),(39.25,-53.625)]:
                xyz=cam.sp.latrec(cam.R+h,np.deg2rad(g.lon)+e/(cam.R*np.cos(np.deg2rad(g.lat))),
                                  np.deg2rad(g.lat)-s/cam.R)
                check(np.linalg.norm(g.exact(e,s,h)-xyz)<1.e-8,"球面地址")
                check(np.linalg.norm(g.axes@np.array(g.radial(e,s))*(cam.R+h)-xyz)<1.e-8,"图面坐标")
                uv=np.array(model.project(xyz))
                approx=project(v,np.array([e,s]),h)
                ds.append([*uv,*approx,np.max(abs(uv-approx))])
            # 对照主导数。中心直接计算未使用行姿态表。
            vel,mat=v.slopes(h)
            actual=[]
            for d in 2*np.eye(3):
                def f(t):
                    e,s,z=t
                    return np.asarray(model.project(g.exact(e,s,h+z)))
                actual.append((f(d)-f(-d))/4)
            a=np.array(actual).T
            motion=np.linalg.solve(a[:,:2],a[:,2])
            report.append(dict(post=n,view=i+1,h=h,n=len(ds),min_line=min(r[1] for r in ds),
                               max_line=max(r[1] for r in ds),max_px=max(r[-1] for r in ds),
                               g_e=motion[0],g_s=motion[1],g_delta_max=np.max(abs(motion-vel)),
                               j_delta_max=np.max(abs(a[:,:2]-mat)),
                               e_col=a[0,0],e_line=a[1,0],s_col=a[0,1],s_line=a[1,1],
                               z_col=a[0,2],z_line=a[1,2],
                               actual_spacing_s_m=2*(1+h/g.r),
                               actual_spacing_e_min_m=2*(1+h/g.r)*np.cos(g.lat0+96/g.r)/g.cl,
                               actual_spacing_e_max_m=2*(1+h/g.r)*np.cos(g.lat0-96/g.r)/g.cl))
    return report


def audit(n,views,other,coeff,truth):
    import dense
    samples=spots(n,views,other)
    q=np.stack(dense.grid(),axis=-1)
    rows=[]
    for c in [np.array([h,*tilt]) for h in (-8000.,0.,8000.) for tilt in TILTS]:
        g=dense.geometry_motion(views,plane(q,c))
        for d in DZ:
            rows.extend(summary(views,q,g,c,d,n,"stress"))
    g=dense.geometry_motion(views,plane(q,coeff))
    for d in (truth-plane(q,coeff),-60.,60.):
        rows.extend(summary(views,q,g,coeff,d,n,"truth" if np.ndim(d) else "fit_limit"))
    return samples,rows


class Synthetic:
    """人工相机。每行观测时刻随南坐标、高程而变，东向投影含周期性指向项。"""
    def __init__(self,period,amp,phase=0.):
        self.period,self.amp,self.phase=period,amp,phase
        self.grid=self

    def radial(self,e,s):
        return e,s

    def project(self,ray,z,diagnostics=True):
        e,s=ray
        line=-.625*s+.04*z
        return .5*e+.17*z+self.jitter(line),line

    def jitter(self,line):
        return self.amp*np.sin(2*np.pi*line/self.period+self.phase)


def constructed():
    import dense
    e,s=dense.grid()
    out=[]
    for period,amp in ((16,0.),(16,.8),(4,.8),(2,.8)):
        v=Synthetic(period,amp)
        g=dense.geometry_motion([v],np.zeros_like(e))[0]
        # 无论指向项多大，投到相同行后它精确消去。平面的真逆位移可解析。
        exact=np.array([.34,-.064])
        for d in (2.,2.5,60.):
            err=norm((g-exact)*d)/2
            out.append(dict(period_lines=period,amp_px=amp,dh=d,dt_lines=.04*d,
                            exact_e=exact[0],exact_s=exact[1],ge_min=g[...,0].min(),ge_max=g[...,0].max(),
                            max_px=err.max(),p95_px=np.percentile(err,95)))
    check(out[2]["max_px"]<1e-10 and out[-1]["max_px"]>.5,"人工推扫控制")
    return out



def fold(n,views):
    """在中间列制造 12 m 台阶。支持充分仍可出现整正投影反向。"""
    import dense
    q=np.stack(dense.grid(),axis=-1)
    d=12.*(q[...,0]>=0)
    p=np.zeros_like(d)
    c=np.zeros(3)
    g=dense.geometry_motion(views,p)
    clean=dense.robust_initial(d,p,np.ones_like(d),np.ones_like(d))
    check(np.isfinite(clean).all(),"台阶被掩膜排除")
    rows=[]
    for i,v in enumerate(views):
        j=jacobian(v,q,c)
        target,pos,linear,_,closure=solve(v,q,c,d,g[i],np.linalg.inv(j))
        edges=np.diff(pos[...,0],axis=1)
        f=np.diff(linear[...,0],axis=1)
        lo,hi=v.sample_span
        ok=np.all(abs(pos)<=96.+1e-8,axis=-1)&(target[...,0]>=lo-.5)&(target[...,0]<hi-.5)
        supported=ok[:,1:]&ok[:,:-1]
        rows.append(dict(dev=n,view=i+1,reversed=int(((edges<=0)&supported).sum()),
                         approximate_reversed=int(((f<=0)&supported).sum()),
                         edges=int(supported.sum()),step_center_m=edges[48,47],
                         height_support=int(np.isfinite(clean).sum()),closure_px=closure))
    return rows


def direct_at_worst(n,views,other,rows):
    """每处最差双景相对误差所在点，重新按不插值的逐时刻相机复查。"""
    import dense
    z=max((r for r in rows if r["case"]=="stress" and r["both"]),
          key=lambda r:r["pair_within_max_px"])
    c=np.array([z["h"],z["east_slope"],z["south_slope"]])
    d=np.full_like(dense.grid()[0],z["dz_m"])
    q=np.stack(dense.grid(),-1)
    m=dense.geometry_motion(views,plane(q,c))
    errors,mask,outputs=[],[],[]
    for i,v in enumerate(views):
        j=jacobian(v,q,c)
        target,pos,linear,_,_=solve(v,q,c,d,m[i],np.linalg.inv(j))
        errors.append((linear-pos)/2.)
        lo,hi=v.sample_span
        mask.append(np.all(abs(pos)<=96.+1e-8,axis=-1)&(target[...,0]>=lo-.5)&(target[...,0]<hi-.5))
        outputs.append((target,pos,linear,j))
    ij=np.unravel_index(np.argmax(np.where(mask[0]&mask[1],norm(errors[1]-errors[0]),-np.inf)),d.shape)
    check(abs(norm(errors[1]-errors[0])[ij]-z["pair_within_max_px"])<1.e-10,"最差点")
    err,closure,interp=[],[],[]
    for (target,pos,linear,j),model,v in zip(outputs,other,views):
        def direct(x,residual):
            return np.asarray(model.project(v.grid.exact(*x,plane(x,c)+residual)))
        true=direct(q[ij],d[ij])
        interp.append(np.max(abs(target[ij]-true)))
        x=pos[ij].copy()
        # 逐行求根的 ET 有限精度会使最后几步跳动。留存最后一步闭合。
        for _ in range(4):
            x-=np.linalg.solve(j[ij],direct(x,0)-true)
        closure.append(norm(direct(x,0)-true))
        err.append((linear[ij]-x)/2.)
    return dict(post=n,h=c[0],slope_e=c[1],slope_s=c[2],dz_m=d[ij],site_e=q[ij][0],site_s=q[ij][1],
                table_pair_px=z["pair_within_max_px"],direct_pair_px=norm(err[1]-err[0]),
                table_minus_direct_max_native_px=max(interp),direct_closure_native_px=max(closure))
