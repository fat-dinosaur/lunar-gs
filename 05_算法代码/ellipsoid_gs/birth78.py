"""E078. Calibrated births from a fixed field. Pure CPU, no reference data."""
from time import perf_counter as clock
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

if __package__:
    from . import insert78 as alg
else:
    import insert78 as alg

field, one, cache = alg.field, alg.one, alg.cache
ARMS = ('keep','guard','ncc','joint','flat','front','color','ncc_raw')
SOURCES = dict(guard='joint', ncc='ncc', joint='joint', flat='flat',
               front='front', color='color', ncc_raw='ncc')
GUARDED = ('guard','ncc','flat','front','color')
GRID = np.arange(96,793)*.5
MAX_EVENTS = 32_000_000
COLS, ROWS = 16, 8
BATCH = 48


def need(ok,why):
    if not ok:
        raise ValueError(why)


def prepare(k,images,src,valid):
    need(field.validate(src)>0 and all(src[key].dtype==np.float32 for key in field.KEYS[:5]),
         'require original single precision')
    ok = np.asarray(valid)
    x = np.asarray(images,float)
    need(ok.shape==x.shape==(2,k.height,k.width) and ok.dtype==bool and
         ((x[ok]>=0)&(x[ok]<=1)).all(),'photos')
    x = np.where(ok,x,0.)
    index = cache.build(k,src,0.,MAX_EVENTS)
    residual = np.where(ok,x-index.image,0.)
    sig = np.array([alg._mad(r[::2][m[::2]]) for r,m in zip(residual,ok)])
    mask = ok[0].copy()
    mask[1::2] = False
    blur = lambda a: gaussian_filter(a.astype(float),1.3,mode='constant')
    score = abs(blur(mask*residual[0]))/np.maximum(blur(mask),1.e-16)
    y,xs = np.ogrid[:k.height,:k.width]
    w,h = k.width-56,k.height-8
    need(w>0 and h>0,'small camera')
    legal = (xs>=52)&(xs<k.width-4)&(y>=4)&(y<k.height-4)&ok[0,y-y%2,xs]
    score[~legal] = 0
    rows,cols = np.where((score>1.e-12)&(score==maximum_filter(score,9)))
    used = set()
    anchors,cells = [],[]
    for j in np.argsort(-score[rows,cols],kind='stable'):
        u,v = int(cols[j]),int(rows[j])
        cell = ((v-4)*ROWS//h)*COLS+(u-52)*COLS//w
        if cell not in used and all(max(abs(a-u),abs(b-v))>4 for a,b in anchors):
            anchors.append((u,v))
            cells.append(cell)
            used.add(cell)
    return alg.Scene(index,x,residual,ok,sig,anchors,GRID), cells


def geometry(k,u,v):
    raw_d = GRID[GRID<=u-4]
    ds = np.repeat(raw_d,len(alg.SIZES))
    sizes = np.resize(alg.SIZES,len(ds))
    geom = one._geometry(k,u,v,ds,sizes)
    legal = np.ones(len(ds),bool)
    for dtype in (np.float64,np.float32):
        d = dtype(k.fx*k.base)/geom['xyz'][:,2].astype(dtype)
        s = np.log(geom['scale'].astype(dtype))
        legal &= (d>=48)&(d<=396)&((s>=-11)&(s<=-1.5)).all(1)
    need(all(np.isfinite(v).all() for v in geom.values()) and (geom['scale']>0).all(),'geometry')
    return {k:v[legal] for k,v in geom.items()},ds[legal],sizes[legal],legal


def propose(scene,u,v,seconds):
    k = scene.index.cam
    t = clock()
    geom,ds,size,legal = geometry(k,u,v)
    tables = {x:np.empty((len(ds),3)) for x in ('joint','flat','front','color')}
    seconds['geometry'] += clock()-t
    for i in range(0,len(ds),BATCH):
        t = clock()
        sl = slice(i,i+BATCH)
        p,g,x,b = cache.windows(scene.index,{key:val[sl] for key,val in geom.items()})
        ok = scene.valid.ravel()[p] & ((p//k.width%k.height)%2==0) & (g>0)
        matrix = lambda z: z.reshape(len(p),-1)
        r = matrix(np.where(ok,scene.residual.ravel()[p],0.))
        x,g,b = matrix(x*ok),matrix(g*ok),matrix(b)
        seconds['lookup'] += clock()-t
        for key in tables:
            t = clock()
            shape = g if key in ('flat','front') else x
            # Never call the synthetic flat shortcut: it hardcodes a 0.2 background.
            back = (np.zeros_like(b) if key=='flat' else
                    matrix(scene.index.image.ravel()[p]) if key=='front' else b)
            tables[key][sl] = alg._fit(r,shape,back,'color' if key=='color' else 'joint',None)
            seconds[key] += clock()-t
    t = clock()
    domain,inv = np.unique(ds,return_inverse=True)
    corr = alg._correlations(scene,u,v,domain) if len(domain) else np.empty(0)
    corr = corr[inv.ravel()]
    seconds['ncc'] += clock()-t
    need(all(np.isfinite(x).all() for x in tables.values()),'fit')
    return dict(ds=ds,size=size,legal=legal,ncc=corr,**geom,**tables)


def nominate(s,j,bank,mode):
    if len(bank['ds'])==0:
        return None
    k = s.index.cam
    u,v = s.anchors[j]
    ds = bank['ds']
    score = bank['joint'][:,0]
    if mode=='ncc':
        corr = bank['ncc']
        if not np.isfinite(corr).any():
            return None
        rank = np.where(ds==ds[np.argmax(corr)],score,-np.inf)
    else:
        rank = bank[mode][:,0]
    i = int(np.argmax(rank))
    gain,a,color = score[i],bank['joint'][i,1],bank['joint'][i,2]
    far = np.flatnonzero(abs(ds-ds[i])>1)
    other = int(far[np.argmax(score[far])]) if len(far) else None
    row = {key:bank[key][i].copy() for key in field.KEYS[:3]}
    p,g,x,b = cache.windows(s.index,{key:val[None] for key,val in row.items()})
    hit = g>0
    delta = x[hit]*a*(color-b[hit])
    pix = p[hit]
    row.update(alpha=float(a),gray=float(color))
    fit = s.valid.ravel()[pix] & ((pix//k.width%k.height)%2==0)
    raw = s.residual.ravel()[pix]
    need(np.isclose(float(((2*raw-delta)*delta)[fit].sum()),gain,rtol=1.e-10,atol=1.e-10),
         'proposal support drift')
    status,alone = alg._gate(s,pix,raw,delta)
    info = dict(anchor=j,u=u,v=v,d=float(ds[i]),size=float(bank['size'][i]),slot=i,
                nomination=float(corr[i] if mode=='ncc' else rank[i]),gain=float(gain),
                far=max(0.,float(score[other])) if other is not None else 0.,far_slot=other,
                far_d=float(ds[other]) if other is not None else None,
                alpha=float(a),gray=float(color),support=hit.sum(2)[0].tolist(),
                isolated=status,groups=alone)
    return alg.Atom(row,pix,delta,g[hit]*a,info)


def retint(s,src):
    """Per anchor, one old event, full two-eye support. Does not change the scene."""
    k = s.index.cam
    n = len(src['id'])
    center = {y*k.width+x:j for j,(x,y) in enumerate(s.anchors)}
    best = [dict(choices=0,reason='no_support',gain=0.) for _ in center]
    if not best:
        return best
    marks = np.full(k.height*k.width,-1,np.int32)
    for p,j in center.items():
        marks[p] = j
    layout = cache._layout(k,src)
    # Matching the exact event key also handles equal-depth foregrounds.
    def weight(rank,i,p,g):
        keys = p*(n+1)+rank
        pos = np.searchsorted(s.index.key,keys)
        need(np.array_equal(keys,s.index.key[pos]),'retint prefix')
        return s.index.trans[pos]*float(src['alpha'][i])*g
    def evaluate(i,hits,p,w):
        valid = s.valid.ravel()[p]
        mask = valid&((p//k.width%k.height)%2==0)
        r = s.residual.ravel()[p]
        den = (w[mask]**2).sum()
        for j in hits:
            best[j]['choices'] += 1
            if best[j]['reason']=='no_support':
                best[j]['reason'] = 'no_positive'
        if den<=0:
            return
        original = float(src['gray'][i])
        c = float(np.float32(np.clip(original+(w[mask]*r[mask]).sum()/den,.0002,.9998)))
        d = (c-original)*w
        gain = float(((2*r-d)*d)[mask].sum())
        uid = int(src['id'][i])
        if gain<=0:
            return
        status,stats = alg._gate(s,p,r,d)
        for j in hits:
            if (gain,-uid) > (best[j]['gain'],-best[j].get('id',uid)):
                best[j] = dict(choices=best[j]['choices'],reason=status,gain=gain,row=int(i),
                               id=uid,old=original,gray=c,groups=stats,support=len(p))
    pending = None
    for rank,i,p,g in cache._events(k,layout):
        if pending is not None and pending[0]!=i:
            evaluate(*pending)
            pending = None
        if not p.size:
            continue
        if p[0]<len(marks):
            hits = marks[p]
            hits = hits[hits>=0]
            if hits.size:
                pending = (i,hits,p,weight(rank,i,p,g))
        elif pending is not None:
            _,hits,left,w = pending
            evaluate(i,hits,np.r_[left,p],np.r_[w,weight(rank,i,p,g)])
            pending = None
    if pending is not None:
        evaluate(*pending)
    return best


def choose(s,proposals,arm):
    """R386 frozen acceptance. Only illegal proposals are removed before guard."""
    if arm=='keep':
        return [],[]
    pool = [a if a is not None and a.info['alpha']>=1.e-5 else None for a in proposals]
    accepted,trail = alg._select(s,pool,'guard' if arm in GUARDED else 'joint')
    by_j = {r['anchor']:r for r in trail}
    order = []
    for i,a in enumerate(proposals):
        if pool[i] is None:
            row = by_j[i]
            if a is not None:
                row.update(a.info,reason='null' if a.info['gain']<=0 else 'alpha_limit')
            elif arm not in ('ncc','ncc_raw'):
                row['reason'] = 'no_shape'
    for row in trail:
        if row['reason']=='conflict':
            test = order+[proposals[row['anchor']]]
            gates = alg._check(s,test)
            row['recheck'] = [dict(anchor=test[j].info['anchor'],reason=gates[j][0],groups=gates[j][1])
                              for j in row['failed']]
        elif row['reason']=='birth':
            order.append(proposals[row['anchor']])
    need(len(order)==len(accepted) and all(x is y for x,y in zip(order,accepted)),'order')
    if accepted:
        post = alg._check(s,accepted)
        for a,(status,_) in zip(accepted,post,strict=True):
            by_j[a.info['anchor']]['after'] = status
    return accepted,sorted(trail,key=lambda r:r['anchor'])


def prediction(scene,accepted):
    image = scene.index.image.copy()
    if accepted:
        pixel,delta,_,_ = alg.changes(accepted)
        image.ravel()[pixel] += delta
    return image


def propose_all(s,src,store,check):
    timers = dict.fromkeys(('geometry','lookup','joint','color','flat','front','ncc'),0.)
    sources = {k:[] for k in ('joint','ncc','flat','front','color')}
    nominations = dict.fromkeys(sources,0.)
    raw,legal = [],[]
    for j,(u,v) in enumerate(s.anchors):
        bank = propose(s,u,v,timers)
        raw.append(len(bank['legal']))
        legal.append(len(bank['ds']))
        for key in sources:
            start = clock()
            sources[key].append(nominate(s,j,bank,key))
            nominations[key] += clock()-start
        store(j,bank)
        check()
    t = clock()
    old = retint(s,src)
    check()
    return sources,old,dict(raw=raw,legal=legal,seconds=timers,nomination=nominations,retint_s=clock()-t)
