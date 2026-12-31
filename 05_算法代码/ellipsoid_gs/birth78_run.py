"""R389: select first, then independently reconstruct sealed CPU predictions. No GPU or scoring."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
             'NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from collections import Counter
from pathlib import Path
import sys
import time
import numpy as np
import psutil
import scipy
import birth78 as b
from birth78 import alg, need, field
import train76_core as c
from train76_core import write, load, arrays, pack, sha, files

HOME = c.EX/'reviews/R389'
sys.path.insert(0,str(HOME))
import naive

START = time.perf_counter()
PROC = psutil.Process()


def limits():
    peak = PROC.memory_info().peak_wset
    elapsed = time.perf_counter()-START
    need(peak<1950*2**20 and elapsed<1500,'resource cap')
    return dict(peak_bytes=peak,elapsed_s=elapsed)


def config():
    names = [c.HERE/x for x in ('birth78.py','birth78_run.py','insert78.py','insert78_cache.py',
             'propose78.py','field.py','train76_core.py','recenter76.py')]
    names += [c.EX/'protocols/E078_从照片新增椭球.md',c.EX/'protocols/E078.json',
              HOME/'naive.py',HOME/'test78.py',c.REC/'E073/starts.json',c.REC/'E073/predictions.json']
    names += [c.HERE/'train_core.py',c.HERE.parent/'stereo_gs/render41.py']
    code = {p.relative_to(c.ROOT).as_posix():sha(p) for p in names}
    e73 = load(c.REC/'E073/predictions.json')
    sources = {key:e73['files']['zer/'+val] for key,val in c.LOCKS.items()}
    return dict(code=code,source=sources,photo=load(c.REC/'E073/starts.json')['source'],
                methods=list(b.ARMS),grid=[48,396,.5],sizes=list(alg.SIZES),cap=b.MAX_EVENTS,
                budget=b.ROWS*b.COLS,python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__)


def inputs(photo,old):
    cfg = config()
    need(all(sha(old/name)==v for name,v in cfg['source'].items()),'source hash')
    k = c.Rig(**load(old/'camera.json')['camera'])
    images,valid,_ = c.photos(photo,k,cfg['photo'])
    src = field.read(old/'base.npz')
    need(field.validate(src)==13580 and src['born'].max()<=120,'source count')
    cfg.update(camera=vars(k),valid=valid.sum((1,2)).tolist())
    return cfg,k,images,valid,src


def select(photo,old,out):
    cfg,k,images,valid,src = inputs(photo,old)
    out.mkdir(parents=True,exist_ok=False)
    (out/'bank').mkdir()
    t = b.clock()
    s,cells = b.prepare(k,images,src,valid)
    setup = b.clock()-t
    limits()
    def store(i,bank):
        pack(out/'bank'/f'{i:03d}.npz',**bank)
    pool,tint,details = b.propose_all(s,src,store,limits)
    write(out/'anchors.json',dict(cells=cells,uv=s.anchors,sigma=s.sigma.tolist(),
          retint=tint,events=len(s.index.key)-1,index_bytes=s.index.nbytes,setup=setup,**details))
    pack(out/'source.npz',image=s.index.image)
    cost = {}
    for method in b.ARMS:
        t = b.clock()
        accepted,trail = b.choose(s,pool.get(b.SOURCES.get(method),[]),method)
        full = alg.append(src,accepted,step=121)
        target = out/method
        target.mkdir()
        pack(target/'state.npz',**full)
        need(all(x.tobytes()==full[key].tobytes() for key,x in field.read(target/'state.npz').items()),
             'write/read')
        write(target/'trace.json',trail)
        pack(target/'prediction.npz',image=b.prediction(s,accepted))
        cost[method] = b.clock()-t
        limits()
    need(cfg==inputs(photo,old)[0],'input drift')
    write(out/'selection.json',dict(config=cfg,files=files(out),selection_seconds=cost,
                                     resource=limits()))
    print('selection',sha(out/'selection.json'),flush=True)


def compare_views(x,y):
    items = {}
    for key in ('image','alpha','z'):
        items[key] = c.diff(x[key],y[key])
    return items


def change(x,y,mask):
    ok = lambda v: (v['alpha']>1.e-6)&(v['z']>0)
    h,i = ok(x),ok(y)
    both = h&i
    mm = 1000*abs(x['z'][both]-y['z'][both])
    return dict(common=int(both.sum()),new=int((~h&i).sum()),lost=int((h&~i).sum()),
                unanswered=int((~h&~i).sum()),above_01mm=int((mm>.1).sum()),mm=c.dist(mm),
                footprint=int(mask.sum()),new_inside=int((mask&~h&i).sum()))


def nearby(k,src,state):
    def points(f):
        x = f['xyz'].astype(float)
        return k.project(x),k.fx*k.base/x[:,2]
    old,d = points(src)
    uv,d1 = points(state)
    return [bool(((np.linalg.norm(old-q,axis=1)<=1)&(abs(d-z)<=1)).any())
            for q,z in zip(uv[len(d):],d1[len(d):],strict=True)]


def summarize(k,src,s,full,view,ref,items,accepted,old_colors,cells):
    n = len(src['id'])
    vis = view['visibility']
    old = c.visible(ref['visibility'])
    new = vis[n:]
    near = nearby(k,src,full)
    support = np.zeros_like(s.valid)
    hits = np.zeros_like(s.valid,dtype=np.int32)
    total_support = 0
    for atom in accepted:
        support.ravel()[atom.pixel] = True
        hits.ravel()[atom.pixel] += 1
        total_support += len(atom.pixel)
    lost = old&~c.visible(vis[:n])
    gains = ((s.photos-ref['image'])**2-(s.photos-view['image'])**2)*s.valid
    reasons = Counter(r['reason'] for r in items)
    chosen = sorted((r for r in items if r['reason']=='birth'),key=lambda x:x['order'])
    counter = []
    for r in chosen:
        j = r['anchor']
        alt = old_colors[j]
        g = sum(r['groups']['gain'])
        gg = sum(alt['groups']['gain']) if alt['gain']>0 else None
        counter.append(dict(anchor=j,cell=cells[j],old_id=alt.get('id'),gain=g,old_gain=gg,
                            explains=bool(alt['reason']=='pass' and gg>=g)))
    local = [q['cell'] for q in counter]
    return dict(moves=len(accepted),near_old=sum(near),missing=len(accepted)-sum(near),
        visibility=dict(old=int(old.sum()),lost=int(lost.sum()),new_both=int(c.visible(new).sum()),
                        new_any_weak=int((~c.visible(new)).sum()),new_min=float(new.min()) if len(new) else None),
        anchors=len(cells),reasons=dict(reasons),column_counts=np.bincount(
            [x%b.COLS for x in local],minlength=b.COLS).tolist(),
        row_counts=np.bincount([x//b.COLS for x in local],minlength=b.ROWS).tolist(),
        overlap_pixels=int((hits>1).sum()),total_support=total_support,
        charge=int(sum(bool(r.get('overlap')) for r in items)),
        final_fail=int(sum(r['after']!='pass' for r in chosen)),
        retint_wins=int(sum(x['explains'] for x in counter)),
        gain=[float(gains[e,p::2].sum()) for e in range(2) for p in range(2)],
        change=[change({k:ref[k][e] for k in ('alpha','z')},{k:view[k][e] for k in ('alpha','z')},
                       support[e]) for e in range(2)]),dict(near=near,retint=counter),support


def replay_banks(out,s,anchors):
    pool = {key:[] for key in dict.fromkeys(b.SOURCES.values())}
    for j,(u,v) in enumerate(s.anchors):
        bank = arrays(out/'bank'/f'{j:03d}.npz')
        geom,ds,size,legal = b.geometry(s.index.cam,u,v)
        for key,val in dict(**geom,ds=ds,size=size,legal=legal).items():
            need(np.array_equal(val,bank[key]),'candidate identity')
        need(len(ds)==anchors['legal'][j],'frozen denominator')
        for mode in pool:
            pool[mode].append(b.nominate(s,j,bank,mode))
    return pool


def audit(photo,old,out):
    lock = load(HOME/'selection.json')
    need(sha(out/'selection.json')==sha(HOME/'selection.json') and
         files(out)==dict(lock['files'],**{'selection.json':sha(HOME/'selection.json')}),'inventory')
    cfg,k,images,valid,src = inputs(photo,old)
    need(cfg==lock['config'],'source change')
    anchors = load(out/'anchors.json')
    s,cells = b.prepare(k,images,src,valid)
    need(anchors['cells']==cells and anchors['uv']==list(map(list,s.anchors))
         and anchors['retint']==b.retint(s,src) and np.array_equal(s.index.image,arrays(out/'source.npz')['image']),
         'anchor replay')
    pool = replay_banks(out,s,anchors)
    ref = naive.render(k,src)
    base_error = float(abs(ref['image']-s.index.image).max())
    need(base_error<=1.e-7,'parent mismatch')
    dgr = [compare_views(arrays(old/('base_'+name+'.npz')),
                         {key:ref[key][i] for key in ('image','alpha','z')})
           for i,name in enumerate(('view','right'))]
    stats = {}
    for method in b.ARMS:
        t = b.clock()
        folder = out/method
        accepted,trail = b.choose(s,pool.get(b.SOURCES.get(method),[]),method)
        need(trail==load(folder/'trace.json'),'decisions')
        full = field.read(folder/'state.npz')
        proof = naive.check(src,folder/'state.npz',rig=k)
        expected = alg.append(src,accepted,step=121)
        need(all(val.tobytes()==full[key].tobytes() for key,val in expected.items()),'append')
        view = naive.render(k,full)
        fast = arrays(folder/'prediction.npz')['image']
        error = float(abs(fast-view['image']).max())
        need(np.array_equal(fast,b.prediction(s,accepted)) and error<=1.e-7,'sparse insertion')
        row,detail,foot = summarize(k,src,s,full,view,ref,trail,accepted,anchors['retint'],cells)
        write(folder/'counterfactual.json',detail)
        pack(folder/'cpu.npz',**view,footprint=foot)
        row.update(check=proof,seconds=b.clock()-t,naive_error=error)
        stats[method] = row
        limits()
    rows = anchors['retint']
    old_ids = [r['id'] for r in rows if r['gain']>0]
    detail = dict(count=len(cells),raw=sum(anchors['raw']),legal=sum(anchors['legal']),
                  sigmas=anchors['sigma'],events=anchors['events'],index_bytes=anchors['index_bytes'],
                  old_trials=sum(r['choices'] for r in rows),old_unique=len(set(old_ids)),
                  old_status=dict(Counter(r['reason'] for r in rows)),
                  seconds=dict(setup=anchors['setup'],shared=anchors['seconds'],
                               nomination=anchors['nomination'],retint=anchors['retint_s'],
                               selection=lock['selection_seconds']))
    same = {m:[a for a in b.ARMS if sha(out/a/'state.npz')==sha(out/m/'state.npz')] for m in b.ARMS}
    write(out/'candidates.json',dict(config=cfg,files=files(out),selection=sha(out/'selection.json'),
          roles=stats,identical_files=same,parent_error=base_error,dgr_contrast=dgr,opportunities=detail,
          selection_resource=lock['resource'],audit_resource=limits(),
          allow_after_native_check=bool(stats['guard']['moves'])))
    print('sealed',sha(out/'candidates.json'))


def verify(out):
    record = c.REC/'E078/candidates.json'
    doc = load(record)
    need(sha(out/'candidates.json')==sha(record) and
         files(out)=={**doc['files'],'candidates.json':sha(record)},'sealed inventory')
    need(all(sha(c.ROOT/p)==h for p,h in doc['config']['code'].items()),'code mismatch')
    need(sha(HOME/'selection.json')==doc['selection'],'selection')
    for method in b.ARMS:
        state = field.read(out/method/'state.npz')
        need(field.validate(state)==13580+doc['roles'][method]['moves'],'field count')
    print('verified',sha(record),len(doc['files']))


if __name__=='__main__':
    args = sys.argv[1:]
    if len(args)==4 and args[0] in ('select','audit'):
        command = select if args[0]=='select' else audit
        command(*map(Path,args[1:]))
    elif len(args)==2 and args[0]=='verify':
        verify(Path(args[1]))
    else:
        raise SystemExit('select A30 E076 NEW | audit A30 E076 RUN | verify RUN')
