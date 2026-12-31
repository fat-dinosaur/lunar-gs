"""Post-hoc temporal localization on saved states. No training, no measured depth."""
from restart88_mech import *
from restart88_trace import frames


def decode(x,k,meta):
    u,v,D = x[:,:3].T
    z = np.float32(k['fx']*k['base'])/D
    xyz = np.stack(((u-k['cx'])*z/k['fx'],(v-k['cy'])*z/k['fy'],z),axis=1)
    q = x[:,3:7]
    return dict(xyz=xyz,scale=np.exp(x[:,7:10]),quat=q/np.linalg.norm(q,axis=1,keepdims=True),
                alpha=1/(1+np.exp(-x[:,10])),gray=1/(1+np.exp(-x[:,11])),**meta)


def direction(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()


def angle(a,b):
    return np.arccos(np.clip(abs((a*b).sum(1)),0.,1.))*180/np.pi


def projected(f,k,ids):
    g = {t:v[ids] for t,v in f.items()}
    v = direction(g['quat'])
    ax = np.argmax(g['scale'],axis=1)
    main = v[np.arange(len(v)),:,ax]
    ratio = g['scale'].max(1)/g['scale'].min(1)
    _,major,minor = ellipse(g,k)
    look = g['xyz'].astype(float)-[k['base'],0.,0.]
    look /= np.linalg.norm(look,axis=1,keepdims=True)
    viewangle = angle(main,look)
    return main,major,minor,ratio,viewangle


def temporal(root,out):
    k = camera(root)
    p0 = root/'photo'
    base = data(p0/'initial.npz')
    meta = {key:base[key] for key in META}
    mask = masks(root)[0][1]
    paths = where(root,'photo')
    saved = [data(p/'final_right.npz',('z',))['z'] for p in paths]
    ids = np.flatnonzero(mask&(saved[0]>0)&(saved[1]>0))
    d = abs(saved[0].ravel()[ids].astype(float)-saved[1].ravel()[ids])
    fixed = ids[np.linspace(0,len(ids)-1,1024,dtype=np.int64)]
    peaks = ids[np.argsort(-d,kind='stable')[:128]]
    yx = np.column_stack(np.unravel_index(np.r_[fixed,peaks],mask.shape))
    far = np.flatnonzero(base['xyz'][:,2]>=30)
    assert len(far)>0
    peak_id = int(load(out/'photo_rays.json')['tail']['peak'][0]['layers'][0][0])
    i = int(np.flatnonzero(meta['id'][far]==peak_id)[0])
    row = far[i]
    start_r = data(p0/'initial_right.npz',('radius',))['radius']
    raw_dis = data(p0/'initial_params.npz',('p',))['p'][:,2]
    init = dict(peak_id=peak_id,initial_radius=int(start_r[row]),initial_D=float(raw_dis[row]),
                H=int(meta['born'][far].sum()),far=len(far),
                radius_max_far=int(start_r[far].max()),radius_max=int(start_r.max()))
    attn = []
    for step,states in enumerate(zip(*(frames(p/'states.npy') for p in paths),strict=True)):
        result = dict(t=step,halves=[])
        major,main,images = [],[],[]
        for x in states:
            f = decode(x,k,meta)
            radius = ellipse(f,k)[0]
            V,s,h,r,a = projected(f,k,far)
            major.append(s)
            main.append(V)
            hit = rays.trace(f,radius,yx,k)
            images.append(hit['full']['z'].astype(float))
            l = hit['layers']
            ix = (l['pix']==1024)&(l['row']==row)
            w = float(l['w'][ix].sum())/max(1.e-12,float(hit['full']['alpha'][1024]))
            result['halves'].append(dict(peak_center_m=float(f['xyz'][row,2]),major_px=s[i],
                  minor_px=h[i],axis_ratio=r[i],angle_deg=a[i],weight=w,max_px=s.max(),
                  median_px=np.median(s),count20=int((s>20).sum()),radius=int(radius[row]),
                  peak_z=images[-1][1024],top_id=int(hit['full']['top_id'][1024])))
        delta = abs(images[0]-images[1])*1000
        both = (images[0]>0)&(images[1]>0)
        for key,sl in [('system',slice(0,1024)),('worst',slice(1024,None))]:
            covered = delta[sl][both[sl]]
            result[key] = dict(n=len(covered),mean_mm=covered.mean() if len(covered) else None,
                       max_mm=covered.max(initial=0.),over1m=int((covered>1000).sum()))
        result.update(peak_gap_mm=float(delta[1024]) if both[1024] else None,
                      max_axis_angle_deg=angle(*main).max(),peak_axis_angle_deg=angle(*main)[i],
                      max_major_diff_px=abs(major[1]-major[0]).max(),
                      max_D_far=float(abs(states[1][far,2]-states[0][far,2]).max()))
        attn.append(result)
        if step in (0,1,2,5,10,20,30,40,50,60):
            print(step,result['system'],result['peak_gap_mm'],result['max_major_diff_px'],flush=True)
    save(out/'timeline.json',dict(start=init,observations=attn))


if __name__=='__main__':
    temporal(*map(Path,sys.argv[1:]))
