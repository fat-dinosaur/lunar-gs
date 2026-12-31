"""E079: one selection, committed selection lock, then one full CPU replay.
No scoring inputs, GPU, optimizer or external renderer. No implicit resume.
"""
from pathlib import Path
from collections import Counter
import sys
from time import perf_counter as clock

START = clock()
# This import fixes CPU thread counts before importing numpy.
import birth78_run as prior
from birth78_run import b, c, field, alg, naive, need, load, write, arrays, sha, pack, files
import tile79 as tile
import numpy as np


HOME = c.EX/'reviews/R396'
RECORD = c.REC/'E079/candidates.json'
CHECK = HOME/'accept.json'
CHOICE = HOME/'selection.json'
LIMIT = 1950*2**20
SECONDS = 1500


class Limits:
    def __init__(self, prior_s=0.):
        self.prior = prior_s

    def __call__(self):
        peak = prior.PROC.memory_info().peak_wset
        elapsed = clock()-START
        need(peak < LIMIT and self.prior+elapsed < SECONDS, 'resource cap')
        return dict(peak_bytes=peak,elapsed_s=elapsed,charged_s=self.prior+elapsed)


def code():
    # Source contracts from R389 remain mandatory. No E078 run directory is read.
    old = load(c.REC/'E078/candidates.json')
    need(old['schema']=='E078.failure.v1' and old['selection'] is None and
         not old['training_allowed'], 'wrong antecedent')
    need(all(sha(c.ROOT/n)==v for n,v in old['code'].items()), 'E078 dependency drift')
    paths = [c.HERE/'tile79.py', c.HERE/'birth79.py', c.EX/'protocols/E079.json',
             c.EX/'protocols/E079_分块新增椭球.md', c.REC/'E078/candidates.json',
             HOME/'test79.py', HOME/'equiv.py', HOME/'brute.py']
    return {p.relative_to(c.ROOT).as_posix():sha(p) for p in paths}


def inputs(photo,old):
    proof = load(CHECK)
    need(proof['accepted'] is True and proof['source']==code(), 'require synthetic acceptance')
    cfg,k,images,valid,src = prior.inputs(photo,old)
    need(cfg['code']==load(c.REC/'E078/candidates.json')['code'], 'prior code')
    cfg['code'].update(proof['source'])
    cfg['code'][CHECK.relative_to(c.ROOT).as_posix()] = sha(CHECK)
    cfg.update(experiment='E079', cap_scope='resident', height=tile.HEIGHT,
               hard_bytes=LIMIT, hard_seconds=SECONDS)
    return cfg,k,images,valid,src


def do_select(photo,old,out,limits):
    cfg,k,images,valid,src = inputs(photo,old)
    (out/'bank').mkdir()
    start = clock()
    s,cells = tile.prepare(k, images, src, valid, limits)
    setup = clock()-start
    limits()
    def store(j,bank):
        pack(out/'bank'/f'{j:03d}.npz',**bank)
    start = clock()
    pool,tint,details = tile.propose_all(s,src,store,limits)
    shared = clock()-start
    write(out/'anchors.json',dict(cells=cells,uv=s.anchors,sigma=s.sigma.tolist(),
          retint=tint,events=s.index.events,index_bytes=s.index.nbytes,setup=setup,
          shared_wall_s=shared,**details))
    pack(out/'source.npz',image=s.index.image)
    cost = {}
    for method in b.ARMS:
        start = clock()
        accepted,trail = b.choose(s,pool.get(b.SOURCES.get(method),[]),method)
        full = alg.append(src,accepted,step=121)
        target = out/method
        target.mkdir()
        pack(target/'state.npz',**full)
        reread = field.read(target/'state.npz')
        need(all(v.dtype==full[key].dtype and v.tobytes()==full[key].tobytes()
                 for key,v in reread.items()),'write/read')
        write(target/'trace.json',trail)
        pack(target/'prediction.npz',image=b.prediction(s,accepted))
        cost[method] = clock()-start
        limits()
    need(cfg==inputs(photo,old)[0],'input drift')
    write(out/'selection.json',dict(config=cfg,files=files(out),selection_seconds=cost,
                                     resource=limits()))
    limits()
    print('selection',sha(out/'selection.json'),flush=True)


def inventory(out):
    lock = load(CHOICE)
    need(sha(out/'selection.json')==sha(CHOICE) and
         files(out)=={**lock['files'],'selection.json':sha(CHOICE)},'selection inventory')
    return lock


def do_audit(photo,old,out,limits,lock):
    cfg,k,images,valid,src = inputs(photo,old)
    need(cfg==lock['config'],'source change')
    anchors = load(out/'anchors.json')
    s,cells = tile.prepare(k,images,src,valid,limits)
    need(anchors['cells']==cells and anchors['uv']==list(map(list,s.anchors)) and
         anchors['sigma']==s.sigma.tolist() and s.index.events==anchors['events'] and
         np.array_equal(s.index.image,arrays(out/'source.npz')['image']), 'anchor replay')
    replay = lambda j: arrays(out/'bank'/f'{j:03d}.npz')
    pool,tint,info = tile.propose_all(s,src,lambda j,data: None,limits,replay=replay)
    need(tint==anchors['retint'] and s.index.nbytes==anchors['index_bytes'] and
         all(info[key]==anchors[key] for key in
             ('raw','legal','tiles','events_by_eye','accounting')), 'census replay')
    ref = naive.render(k,src)
    base_error = float(abs(ref['image']-s.index.image).max())
    need(base_error<=1.e-7,'parent mismatch')
    dgr = [prior.compare_views(arrays(old/('base_'+name+'.npz')),
                         {key:ref[key][i] for key in ('image','alpha','z')})
           for i,name in enumerate(('view','right'))]
    limits()
    stats = {}
    for method in b.ARMS:
        start = clock()
        folder = out/method
        accepted,trail = b.choose(s,pool.get(b.SOURCES.get(method),[]),method)
        need(trail==load(folder/'trace.json'),'decisions')
        full = field.read(folder/'state.npz')
        proof = naive.check(src,folder/'state.npz',rig=k)
        expected = alg.append(src,accepted,step=121)
        need(all(v.dtype==full[key].dtype and v.tobytes()==full[key].tobytes()
                 for key,v in expected.items()),'append')
        view = naive.render(k,full)
        fast = arrays(folder/'prediction.npz')['image']
        error = float(abs(fast-view['image']).max())
        need(np.array_equal(fast,b.prediction(s,accepted)) and error<=1.e-7,'sparse insertion')
        row,detail,foot = prior.summarize(k,src,s,full,view,ref,trail,accepted,tint,cells)
        write(folder/'counterfactual.json',detail)
        pack(folder/'cpu.npz',**view,footprint=foot)
        row.update(check=proof,seconds=clock()-start,naive_error=error)
        stats[method] = row
        limits()
    old_ids = [r['id'] for r in tint if r['gain']>0]
    detail = dict(count=len(cells),raw=sum(anchors['raw']),legal=sum(anchors['legal']),
        sigmas=anchors['sigma'],events=anchors['events'],index_bytes=anchors['index_bytes'],
        events_by_eye=info['events_by_eye'],accounting=info['accounting'],tiles=info['tiles'],
        old_trials=sum(r['choices'] for r in tint),old_unique=len(set(old_ids)),
        old_status=dict(Counter(r['reason'] for r in tint)),
        seconds=dict(setup=anchors['setup'],shared=anchors['seconds'],
            shared_wall=anchors['shared_wall_s'],nomination=anchors['nomination'],
            retint=anchors['retint_s'],selection=lock['selection_seconds']))
    same = {m:[a for a in b.ARMS if sha(out/a/'state.npz')==sha(out/m/'state.npz')]
            for m in b.ARMS}
    need(cfg==inputs(photo,old)[0],'final input drift')
    final = files(out)
    need(all(final[name]==digest for name,digest in lock['files'].items()) and
         final['selection.json']==sha(CHOICE), 'sealed drift')
    write(out/'candidates.json',dict(id='E079',schema='E079.candidates.v1',status='cpu_verified',
          config=cfg,files=final,selection=sha(out/'selection.json'),roles=stats,
          identical_files=same,parent_error=base_error,dgr_contrast=dgr,opportunities=detail,
          selection_resource=lock['resource'],audit_resource=limits(),
          allow_after_native_check=bool(stats['guard']['moves'])))
    limits()
    print('sealed',sha(out/'candidates.json'))


def verify(out):
    need(not (out/'failure.json').exists(), 'blocked')
    doc = load(RECORD)
    need(doc['id']=='E079' and doc['status']=='cpu_verified' and
         sha(out/'candidates.json')==sha(RECORD) and
         files(out)=={**doc['files'],'candidates.json':sha(RECORD)},'sealed inventory')
    need(all(sha(c.ROOT/p)==h for p,h in doc['config']['code'].items()),'code mismatch')
    need(sha(CHOICE)==doc['selection']==sha(out/'selection.json'),'selection')
    lock = load(CHOICE)
    need(all(doc['files'][n]==h for n,h in lock['files'].items()),'selection files')
    need(doc['config']==lock['config'] and set(doc['roles'])==set(b.ARMS),'contract')
    for method in b.ARMS:
        state = field.read(out/method/'state.npz')
        need(field.validate(state)==13580+doc['roles'][method]['moves'],'field count')
    print('verified',sha(RECORD),len(doc['files']))


def run(stage,photo,old,out):
    need(out.name=='r396-lock' and out.parent.name=='E079', 'dedicated directory only')
    if stage=='select':
        need(not CHOICE.exists() and not RECORD.exists(), 'already sealed')
        out.mkdir(parents=True,exist_ok=False)
    else:
        need(stage=='audit' and CHOICE.is_file() and not RECORD.exists()
             and not (out/'failure.json').exists() and not (out/'candidates.json').exists(),
             'audit state')
    limits = Limits()
    try:
        if stage=='select':
            do_select(photo,old,out,limits)
        else:
            lock = inventory(out)
            limits.prior = lock['resource']['elapsed_s']
            limits()
            do_audit(photo,old,out,limits,lock)
    except BaseException as e:
        # No exception text or user paths in receipts. Preserve partial artifacts.
        frames = []
        t = e.__traceback__
        while t:
            frames.append((Path(t.tb_frame.f_code.co_filename).name, t.tb_lineno))
            t = t.tb_next
        write(out/'failure.json',dict(id='E079',schema='E079.failure.v1',stage=stage,
            error=type(e).__name__,frames=frames,elapsed_s=clock()-START+limits.prior,
            peak_bytes=prior.PROC.memory_info().peak_wset,training_allowed=False,
            selection=sha(CHOICE) if CHOICE.is_file() else None,files=files(out)))
        raise


if __name__=='__main__':
    args = sys.argv[1:]
    if len(args)==4 and args[0] in ('select','audit'):
        run(args[0],*map(Path,args[1:]))
    elif len(args)==2 and args[0]=='verify':
        verify(Path(args[1]))
    else:
        raise SystemExit('select A30 E076 NEW | audit A30 E076 RUN | verify RUN')
