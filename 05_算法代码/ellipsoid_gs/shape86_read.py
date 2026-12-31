"""R406. Fixed-domain diagnostics of complete, reloaded native fields."""
import numpy as np
import shape86 as model
from shape86 import need, read, field


def params_after(before, role, h, widths):
    """The direct table keeps the same D, z, source. Other fields describe the new factor."""
    p = {n:v.copy() for n,v in before.items()}
    if role in ('bridge','dual','left','tied'):
        l,r,t = widths.T
        p['sx'][h] = l[h.ravel()]
        p['sy'][h] = t[h.ravel()]
        p['tau'][h] = .6*r[h.ravel()]
        p['slope'][h] = np.stack((1.-.8*r/l,np.zeros_like(t)),1)[h.ravel()]
    if role=='pin':
        p['sx'][h] = p['sy'][h] = .285
    if role in ('narrow','no_anchor_narrow','edge'):
        change = h if role!='edge' else h&model.edge_mask(before['z']).reshape(h.shape)
        for key in ('sx','sy','tau'):
            p[key][change] *= .16
    return p


def native_check(k, state, params, target):
    """Check the full pulled-back factor, not only two projections. CPU model of step 0."""
    chart = k.chart(state['xyz'])
    np.testing.assert_allclose(chart[:,2],params['D'].ravel(),rtol=0.,atol=1.e-8)
    np.testing.assert_allclose(state['xyz'][:,2],params['z'].ravel(),rtol=0.,atol=1.e-12)
    p = chart.astype('f4')
    u,v,d = p.T
    need(((d>0)&(k.fx*k.base/d>.21)&(k.fx*k.base/d<120)).all(),'fp32 z')
    for coord,n,c in ((u,k.width,k.cx),(u-d+k.offset,k.width,k.right_cx),(v,k.height,k.cy)):
        need(((coord>=0)&(coord<=n-1)&(abs(coord-c)<=.65*n)).all(),'fp32 viewport')
    # Recover conditional disparity standard deviation from metric axes.
    peak = 0.
    for start in range(0,len(u),8192):
        s = slice(start,start+8192)
        x,y,z = state['xyz'][s].T
        ax,ay,az = (field.matrices(state['quat'][s])*state['scale'][s,None,:]).transpose(1,0,2)
        du = (ax-az*(x/z)[:,None])*(k.fx/z)[:,None]
        dv = (ay-az*(y/z)[:,None])*(k.fy/z)[:,None]
        dd = -az*(k.fx*k.base/z**2)[:,None]
        gx,gy = params['slope'].reshape(-1,2)[s].T
        white = np.stack((du/params['sx'].ravel()[s,None],dv/params['sy'].ravel()[s,None],
                          (dd-du*gx[:,None]-dv*gy[:,None])/params['tau'].ravel()[s,None]),1)
        peak = max(peak,float(abs(white@white.swapaxes(1,2)-np.eye(3)).max()))
    need(peak<1.e-7,'chart factor')
    return peak


def shape_change(base,state,target):
    h = state['born']==1
    size = state['scale'][h]
    ratio = size/base['scale'][h]
    mask = np.any(abs(size-base['scale'][h])>1.e-12,axis=1)
    dot = abs((base['quat'][h]*state['quat'][h]).sum(1))
    angle = 2*np.degrees(np.arccos(dot.clip(0.,1.)))
    # q and sign/permutation of equivalent principal axes are not physical orientation.
    M,Q = [field.covariance(a['quat'][h],a['scale'][h]) for a in (base,state)]
    count = (np.linalg.norm(M-Q,axis=(1,2))>1.e-10*np.linalg.norm(M,axis=(1,2)))
    return dict(changed_axes=int(mask.sum()),changed_covariance=int(count.sum()),
                quat_rep_deg_mean=float(angle.mean()),mean_axis_ratio=ratio.mean(0).tolist(),
                min_axis_m=float(size.min()),max_aspect=float((size.max(1)/size.min(1)).max()),
                mean_area_px2=(9*np.pi*np.sqrt(np.linalg.det(target[h]+.30*np.eye(2)))).mean(0).tolist())


def diagnostics(data,base,state,eye,view,domain):
    """Independent projection targets for the same centres, never reference geometry."""
    k = data.camera
    z = model.targets(k,base,eye)
    alpha = view['alpha']
    answered = alpha>1.e-6
    pair = (z>0)&domain&answered
    dz = view['z'][pair]-z[pair]
    obj = model.loss(eye,alpha,view['z']*alpha,view['image'],z,
                     data.gray[eye].astype(float)/255.)
    mass = view['mass']
    h = state['born']==1
    cells = {}
    for label,mask in (('O',~h),('H',h)):
        m = mass[mask]
        cells[label] = dict(kernels=int(mask.sum()),zero=int((m==0).sum()),
                            below_half=int((m<.5).sum()),mean=float(m.mean()) if m.size else None)
    return dict(target=int(((z>0)&domain).sum()),paired=int(pair.sum()),
                abs_mm=float(1000*abs(dz).mean()) if dz.size else None,
                gt10=int((abs(dz)>.010).sum()),toward=int((dz<-.010).sum()),
                away=int((dz>.010).sum()),objective=float(obj[domain].sum()),
                unread=int((domain&~answered).sum()),mass_by_source=cells)


def interference(k,state,eye,use,ref):
    """Only for reporting. Count incoming/outgoing mass on unlike proxy depths."""
    r = ref.ravel()
    total = far = first = count = 0
    by = np.zeros(len(state['id']))
    self_weight = 0.
    for p,i,a,_,_ in model._events(k,state,eye,use,False):
        _,_,_,w,_ = model._layers(p,i,a,state)
        hit = r[p]>0
        z = state['xyz'][i,2]
        excess = (z<r[p]-.010)&hit
        unlike = (abs(z-r[p])>.010)&hit
        if not eye:
            u,v = np.floor(k.project(state['xyz'][i],eye)+.5).astype(np.int64).T
            self_weight += w[p==v*np.int64(k.width)+u,0].sum()
        count += len(p)
        first += float(w[excess,0].sum())
        total += float(w[hit,0].sum())
        far += float(w[unlike,0].sum())
        by += np.bincount(i,weights=w[:,0]*unlike,minlength=len(by))
    return dict(events=int(count),target_mass=float(total),foreign_mass=float(far),
                foreground=float(first),fraction=float(far/total) if total else None,
                out_O=float(by[state['born']==0].sum()),out_H=float(by[state['born']==1].sum()),
                self_mass=float(self_weight) if not eye else None)
