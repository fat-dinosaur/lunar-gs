"""Post-hoc falsifiers. Analytic conic at one endpoint ray; no optimisation."""
from restart88_mech import *
from restart88_trace import frames


def ray_values(k,scene,row,yx):
    from scipy.spatial.transform import Rotation
    xyz = scene['xyz'][row].astype(float)-[k['base'],0.,0.]
    x,y,z = xyz
    mat = Rotation.from_quat(scene['quat'][row,[1,2,3,0]].astype(float)).as_matrix()
    axes = mat*scene['scale'][row].astype(float)
    m = np.array([k['fx']*x/z+k['right_cx'],k['fy']*y/z+k['cy']])
    A = np.array([[k['fx']/z,0,-k['fx']*x/z**2],[0,k['fy']/z,-k['fy']*y/z**2]])@axes
    S = A@A.T+.3*np.eye(2)
    eig,rot = np.linalg.eigh(S)
    dx = (np.array(yx[::-1])-m)@rot
    maha = (dx/np.sqrt(eig))**2
    h = float(scene['alpha'][row])*np.exp(-.5*maha.sum())
    return dict(z=z,screen=m.tolist(),std_px=np.sqrt(eig).tolist(),alpha=float(scene['alpha'][row]),
                h=h,components=maha.tolist(),total=maha.sum(),above=bool(h>=1/255))


def start_trace(root,k):
    init = data(root/'photo/initial.npz')
    g = data(root/'group/initial.npz')
    o = init['born']==0
    need(all(np.array_equal(init[tag][o],g[tag][o]) for tag in init),'photo/group O')
    d = {}
    for job in ('photo','mix'):
        A,B = where(root,job)
        s0 = data(root/origin(job)/'initial.npz')
        r = [frames(f/'states.npy') for f in (A,B)]
        x,y = next(r[0]),next(r[1])
        rec = []
        for j in range(1,4):
            u,v = next(r[0]),next(r[1])
            m = abs(u-v)>5.e-6+4*np.maximum(np.spacing(abs(u)),np.spacing(abs(v)))
            ids,cols = np.nonzero(m)
            row = dict(count=len(ids),O=int(o[ids].sum()),first=None)
            if len(ids):
                i,c = int(ids[0]),int(cols[0])
                row['first'] = dict(id=int(s0['id'][i]),dim=c,values=list(map(float,(x[i,c],y[i,c],u[i,c],v[i,c]))),
                                    ulps=float(abs(u[i,c]-v[i,c])/np.spacing(abs(u[i,c]))),
                                    initial_z=float(s0['xyz'][i,2]))
            rec.append(row)
            x,y = u,v
        d[job] = rec
    return d


def test(root,out):
    k = camera(root)
    frameset = where(root,'photo')
    init = data(root/'photo/initial.npz')
    a = [data(path/'final.npz') for path in frameset]
    b = [data(path/'final_right.npz') for path in frameset]
    mask = masks(root)[0][1]
    both = mask&(b[0]['z']>0)&(b[1]['z']>0)
    valid = np.flatnonzero(both)
    pts = valid[np.linspace(0,len(valid)-1,8192,dtype=np.int64)]
    peak = int(np.argmax(np.where(both,abs(b[0]['z'].astype(float)-b[1]['z']),-1.)))
    ij = np.column_stack(np.unravel_index(np.r_[pts,peak],both.shape))
    target = [f['z'][tuple(ij.T)].astype(float) for f in b]
    base = 1000*abs(target[0]-target[1])
    cut = init['xyz'][:,2]>=10.
    extreme = init['xyz'][:,2]>=30.
    O = init['born']==0
    scenes = [rays.trace(f,v['radius'],ij,k) for f,v in zip(a,b)]
    root_id = scenes[0]['full']['top_id'][-1]
    i = int(np.flatnonzero(a[0]['id']==root_id)[0])
    assert i in np.flatnonzero(extreme)
    peak_ray = [ray_values(k,f,i,ij[-1]) for f in a]
    record = dict(early=start_trace(root,k),peak=peak_ray,
                  far_primary=int((cut&O).sum()),far_added=int((cut&~O).sum()),
                  domains=len(ij)-1,peak_source=int(root_id))
    sim = [v['full']['z'].astype(float) for v in scenes]
    record['base'] = assess(sim[0][:-1],sim[1][:-1],base[:-1])
    record['errors'] = [assess(x[:-1],y[:-1],base[:-1]) for x,y in zip(target,sim)]
    cases = dict(radius=(cut,()),q10=(cut,('quat',)),xyz10=(cut,('xyz',)),
                 all10=(cut,('xyz','quat','scale','alpha')),allnear=(~cut,('xyz','quat','scale','alpha')),
                 q_all=(np.ones(N,bool),('quat',)),scale_all=(np.ones(N,bool),('scale',)),
                 xyz_all=(np.ones(N,bool),('xyz',)),alpha_all=(np.ones(N,bool),('alpha',)))
    cases['peak_only'] = (np.arange(N)==i,('quat',))
    for name,(ids,params) in cases.items():
        results = []
        for j in range(2):
            g = a[j].copy()
            for param in params:
                g[param] = g[param].copy()
                g[param][ids] = a[1-j][param][ids]
            rad = b[j]['radius'].copy()
            rad[ids] = ellipse({key:v[ids] for key,v in g.items()},k)[0]
            z = rays.trace(g,rad,ij,k)['full']['z'].astype(float)
            results.append(dict(change=assess(z[:-1],sim[1-j][:-1],base[:-1]),peak_z=z[-1],
                                ray=ray_values(k,g,i,ij[-1])))
        record[name] = results
        print(name,[(round(r['change']['mean'],3),r['change']['missing'],round(float(r['peak_z']),4)) for r in results],
              flush=True)
    save(out/'explain.json',record)


if __name__=='__main__':
    test(*map(Path,sys.argv[1:]))
