"""Conditional decomposition of fixed predicted fields. NO optimisation or reference."""
from restart88 import *
sys.path.insert(0,str(REV/'R408'))
import rays


def ellipse(f,k,e=1):
    # Direct double precision pushforward. Return unclipped major and minor std in pixels.
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_quat(f['quat'][:,[1,2,3,0]].astype(float)).as_matrix()
    x,y,z = f['xyz'].astype(float).T
    axes = rot*f['scale'][:,None,:]
    u = k['fx']/z[:,None]*(axes[:,0]-((x-e*k['base'])/z)[:,None]*axes[:,2])
    v = k['fy']/z[:,None]*(axes[:,1]-(y/z)[:,None]*axes[:,2])
    a,b,c = (u*u).sum(1)+.3,(u*v).sum(1),(v*v).sum(1)+.3
    mid = (a+c)*.5
    h = np.hypot((a-c)*.5,b)
    radius = np.ceil(3*np.sqrt(mid+np.maximum(h,np.sqrt(.1)))).astype(np.int32)
    return radius,np.sqrt(mid+h),np.sqrt(mid-h)


def assess(a,b,base):
    valid = (a>0)&(b>0)
    n = int(valid.sum())
    d = abs(a[valid].astype(float)-b[valid])*1000
    return dict(n=n,missing=len(valid)-n,mean=d.mean() if n else None,max=d.max() if n else None,
                original=base[valid].mean() if n else None,tail_lost=base[~valid].sum()/max(1.e-12,base.sum()))


def summary(rows,f,frame,indices,sz,cam):
    yx = indices
    def gap(a,b):
        return abs(a.astype(float)-b)*1000
    src = [a['z'][tuple(yx.T)] for a in frame]
    base = gap(*src)
    near = sz<10
    keep = dict(O=f[0]['born']==0,H=f[0]['born']==1,near=near,far=~near,tail=sz>=30)
    sims = [rays.trace(q,im['radius'],yx,cam,order_z=sz,drops=keep,native=im)
            for q,im in zip(f,frame)]
    def describe(ix):
        idx = base[ix]
        collect = lambda pair:assess(pair[0][ix],pair[1][ix],idx)
        doc = dict(native_mean=idx.mean(),native_max=idx.max(),n=len(idx))
        doc['checks'] = []
        for side,sim in enumerate(sims):
            err = sim['error']
            detail = collect([src[side],sim['full']['z']])
            doc['checks'].append(dict(depth=detail,image_max=abs(err['image'][ix]).max(),
                        alpha_max=abs(err['alpha'][ix]).max()))
        for key in ('full','fixed'):
            doc[key] = collect([s[key]['z'] for s in sims])
        for key in keep:
            doc['drop_'+key] = collect([s['drop'][key]['z'] for s in sims])
        for side in (0,1):
            L = sims[side]['layers']
            order = np.lexsort((L['row'],f[1-side]['xyz'][L['row'],2],L['pix']))
            alt = rays._composite(L,perm=order)[0]['z']
            doc['order'+str(1-side)] = collect([alt,sims[1-side]['full']['z']])
        common = (sims[0]['full']['z']>0)&(sims[1]['full']['z']>0)
        sign = np.sign(sims[1]['full']['z'].astype(float)-sims[0]['full']['z'])
        target = float(gap(sims[0]['full']['z'],sims[1]['full']['z'])[ix][common[ix]].sum())
        yes = np.zeros(len(base),bool)
        yes[ix] = common[ix]
        top = [q['full']['top_id'] for q in sims]
        switched = top[0]!=top[1]
        doc['switch'] = int(switched[yes].sum())
        doc['switch_share'] = base[yes&switched].sum()/max(1.e-12,base[yes].sum())
        # Symmetric identity. Compute each normalised weight using double sums of the CPU weights.
        dz = np.diff(np.stack([v['xyz'][:,2].astype(float) for v in f]),axis=0)[0]
        zm = (f[0]['xyz'][:,2].astype(float)+f[1]['xyz'][:,2])*.5
        center,weight = np.zeros(len(sz)),np.zeros(len(sz))
        reconstructed = np.zeros(len(base))
        normalized = []
        for j,sim in enumerate(sims):
            L = sim['layers']
            pix,row = L['pix'],L['row']
            w = L['w']/np.maximum(1.e-20,np.bincount(pix,weights=L['w'],minlength=len(base))[pix])
            normalized.append(w)
            code = 1000*sign[pix]*yes[pix]
            cd = .5*w*dz[row]
            wd = (2*j-1)*w*(zm[row]-2.)
            center += np.bincount(row,weights=code*cd,minlength=len(sz))
            weight += np.bincount(row,weights=code*wd,minlength=len(sz))
            reconstructed += np.bincount(pix,weights=cd+wd,minlength=len(base))
        doc['share'] = {key:dict(weight=weight[m].sum()/max(1.e-9,target),
                                     center=center[m].sum()/max(1.e-9,target)) for key,m in keep.items()}
        doc['total_center'] = center.sum()/max(1.e-9,target)
        doc['total_weight'] = weight.sum()/max(1.e-9,target)
        doc['id_error_mm'] = float(abs(1000*reconstructed-(sims[1]['full']['z'].astype(float)-
                                             sims[0]['full']['z'])*1000)[yes].max(initial=0.))
        doc['peak'] = []
        j = int(ix[np.argmax(idx)])
        for sim,w in zip(sims,normalized):
            L = sim['layers']
            use = np.flatnonzero((L['pix']==j)&(w>0))
            chosen = use[np.argsort(-w[use])[:6]]
            doc['peak'].append(dict(yx=yx[j].tolist(),depth=float(sim['full']['z'][j]),
                layers=[[int(L['id'][i]),int(L['born'][i]),float(w[i]),float(L['z'][i])] for i in chosen]))
        return doc
    docs = {key:describe(ix) for key,ix in rows.items()}
    if (sz>=30).any():
        # Same far block for both shots. Hold all other endpoint parameters as saved.
        tail = sz>=30
        for tag,params in [('radius',()),('rotation',('quat',)),('scale',('scale',)),
                    ('centre',('xyz',)),('opacity',('alpha',)),('shape',('quat','scale')),
                    ('whole',('xyz','scale','quat','alpha','gray'))]:
            output = []
            for j in (0,1):
                g = f[j].copy()
                for key in params:
                    g[key] = g[key].copy()
                    g[key][tail] = f[1-j][key][tail]
                rad = frame[j]['radius'].copy()
                partial = {key:x[tail] for key,x in g.items()}
                rad[tail] = ellipse(partial,cam)[0]
                val = rays.trace(g,rad,yx,cam)['full']['z']
                output.append(val)
            for key,ix in rows.items():
                docs[key][tag] = [assess(output[j][ix],sims[1-j]['full']['z'][ix],base[ix]) for j in (0,1)]
    return docs


def evaluate(root,job,k,mask):
    init = data(root/origin(job)/'initial.npz')
    f,im = [[data(p/name) for p in where(root,job)] for name in ('final.npz','final_right.npz')]
    use = mask&(im[0]['z']>0)&(im[1]['z']>0)
    valid = np.flatnonzero(use)
    dz = abs(im[0]['z'].ravel()[valid].astype(float)-im[1]['z'].ravel()[valid])
    regular = np.linspace(0,len(valid)-1,min(1024,len(valid)),dtype=np.int64)
    top = np.argsort(-dz,kind='stable')[:128]
    yx = np.column_stack(np.unravel_index(valid[np.r_[regular,top]],mask.shape))
    ix = dict(regular=np.arange(len(regular)),tail=np.arange(len(top))+len(regular))
    return summary(ix,f,im,yx,init['xyz'][:,2],k)


if __name__=='__main__':
    root,out = map(Path,sys.argv[1:])
    need(load(out/'identity.json')['seal']==PIN,'identity')
    k = camera(root)
    mask = masks(root)[0][1]
    for job in ('photo','mix','group'):
        a = evaluate(root,job,k,mask)
        save(out/(job+'_rays.json'),a)
        for key,q in a.items():
            print(job,key,q['native_mean'],q['full']['mean'],q['fixed']['mean'],q['total_weight'],
                  q['drop_tail']['mean'],q['drop_tail']['missing'],flush=True)
