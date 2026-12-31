"""E080 CPU protocol. Reuse frozen scientific operations, never E079 outputs."""
from pathlib import Path
from collections import Counter
from time import perf_counter as clock
import sys
START = clock()
import birth79 as old
from birth79 import prior, b, c, field, alg, naive, need, load, write, arrays, sha, pack, files
import tile80 as tile
import numpy as np

HOME = c.EX/'reviews/R399'
RECORD = c.REC/'E080/candidates.json'
CHECK = HOME/'accept.json'
CHOICE = HOME/'selection.json'
LIMIT = 1950*2**20
SECONDS = 1500
TOL = 1.e-7


class Limits:
    def __init__(self):
        self.prior = 0.

    def __call__(self):
        peak = prior.PROC.memory_info().peak_wset
        elapsed = clock()-START
        need(peak<LIMIT and self.prior+elapsed<SECONDS,'resource cap')
        return dict(peak_bytes=peak,elapsed_s=elapsed,charged_s=self.prior+elapsed)


def code():
    paths = [c.HERE/f for f in ('birth79.py','tile79.py','tile80.py','birth80.py')]
    paths += [HOME/f for f in ('oracle.py','test80.py')]
    paths += [HOME.parent/'R396'/name for name in ('equiv.py','brute.py','test79.py')]
    paths += [c.EX/'protocols'/name for name in
              ('E079.json','E079_分块新增椭球.md','E080.json','E080_完整新增复核.md')]
    return {**prior.config()['code'],**{p.relative_to(c.ROOT).as_posix():sha(p) for p in paths}}


def inputs(photo,base):
    proof = load(CHECK)
    need(proof['accepted'] is True and proof['source']==code(),'synthetic gate')
    cfg,k,images,valid,src = prior.inputs(photo,base)
    cfg['code'] = {**proof['source'],CHECK.relative_to(c.ROOT).as_posix():sha(CHECK)}
    cfg.update(experiment='E080',cap_scope='resident',height=tile.HEIGHT,key='checked-int64-v1',
               hard_bytes=LIMIT,hard_seconds=SECONDS)
    need(valid.flags.c_contiguous and images.flags.c_contiguous,'training array layout')
    return cfg,k,images,valid,src


def select(photo,base,out,limits):
    # Separate globals also allow an in-memory synthetic fixture without touching other modules.
    call = tile.private(old.do_select,inputs=inputs,tile=tile)
    need(call.__globals__['tile'] is tile and old.tile is not tile,'unbound generator')
    call(photo,base,out,limits)


def difference(saved,test,tol):
    if saved.shape!=test.shape or saved.ndim!=3 or len(saved)!=2:
        return dict(ok=False,shape=False,saved=list(saved.shape),other=list(test.shape),eyes=[])
    cells = []
    for eye,(x,y) in enumerate(zip(saved,test,strict=True)):
        with np.errstate(invalid='ignore',over='ignore'):
            d = abs(x.astype(float)-y.astype(float))
        finite = np.isfinite(d)&np.isfinite(x)&np.isfinite(y)
        bad = ~finite|(d>tol)
        def coord(pos):
            v,u = divmod(int(pos),d.shape[1])
            return [eye,v,u]
        maximum = np.where(finite,d,-1.)
        cells.append(dict(eye=eye,finite=bool(finite.all()),invalid=int((~finite).sum()),
            fail=int(bad.sum()),first=coord(bad.argmax()) if bad.any() else None,
            peak=coord(maximum.argmax()) if finite.any() else None,
            max_abs=float(maximum.max()) if finite.any() else None))
    return dict(ok=all(x['fail']==0 for x in cells),shape=True,eyes=cells)


def diagnostic(folder,saved,replay,canvas):
    A = difference(saved,replay,0.)
    B = difference(saved,canvas,TOL)
    result = dict(A=A,B=B,tolerance=TOL)
    write(folder/'diagnostic.json',result)
    if not A['ok'] or not B['ok']:
        data = dict(saved=saved,replay=replay,canvas=canvas)
        for key,val in (('A',replay),('B',canvas)):
            if val.shape==saved.shape:
                with np.errstate(invalid='ignore',over='ignore'):
                    data[key] = saved.astype(float)-val.astype(float)
        pack(folder/'mismatch.npz',**data)
        raise ValueError('sparse prediction comparison failed')
    return result


def audit(photo,base,out,limits):
    lock = load(CHOICE)
    limits.prior = lock['resource']['elapsed_s']
    need(sha(out/'selection.json')==sha(CHOICE) and
         files(out)=={**lock['files'],'selection.json':sha(CHOICE)},'selection drift')
    limits()
    cfg,k,images,valid,src = inputs(photo,base)
    need(cfg==lock['config'],'input change')
    anchors = load(out/'anchors.json')
    s,cells = tile.prepare(k,images,src,valid,limits)
    need(anchors['cells']==cells and anchors['uv']==list(map(list,s.anchors)) and
         anchors['sigma']==s.sigma.tolist() and s.index.events==anchors['events'] and
         np.array_equal(s.index.image,arrays(out/'source.npz')['image']),'anchors')
    replay = lambda j: arrays(out/'bank'/f'{j:03d}.npz')
    pool,tint,info = tile.propose_all(s,src,lambda j,data:None,limits,replay=replay)
    need(tint==anchors['retint'] and s.index.nbytes==anchors['index_bytes'] and
         all(info[x]==anchors[x] for x in ('raw','legal','tiles','events_by_eye','accounting')),'replay')
    ref = naive.render(k,src)
    parent = difference(s.index.image,ref['image'],TOL)
    write(out/'parent.json',parent)
    need(parent['ok'],'reference-free parent redraw')
    tile.finite(*ref.values())
    dgr = [prior.compare_views(arrays(base/('base_'+name+'.npz')),
             {key:ref[key][i] for key in ('image','alpha','z')}) for i,name in enumerate(('view','right'))]
    stats = {}
    limits()
    for method in b.ARMS:
        start = clock()
        folder = out/method
        accepted,trail = b.choose(s,pool.get(b.SOURCES.get(method),[]),method)
        need(trail==load(folder/'trace.json'),'trace')
        full = field.read(folder/'state.npz')
        proof = naive.check(src,folder/'state.npz',rig=k)
        expected = alg.append(src,accepted,step=121)
        need(all(v.dtype==full[key].dtype and v.tobytes()==full[key].tobytes()
                 for key,v in expected.items()),'append')
        view = naive.render(k,full)
        fast = arrays(folder/'prediction.npz')['image']
        diagnosis = diagnostic(folder,fast,b.prediction(s,accepted),view['image'])
        tile.finite(*view.values())
        error = max(col['max_abs'] for col in diagnosis['B']['eyes'])
        row,detail,foot = prior.summarize(k,src,s,full,view,ref,trail,accepted,tint,cells)
        need(foot.flags.c_contiguous and len(accepted)<=len(cells)<=128 and
             all(x.pixel.dtype==np.int64 for x in accepted),'coverage')
        write(folder/'counterfactual.json',detail)
        pack(folder/'cpu.npz',**view,footprint=foot)
        row.update(check=proof,seconds=clock()-start,naive_error=error,diagnostic=diagnosis)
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
    same = {m:[a for a in b.ARMS if sha(out/a/'state.npz')==sha(out/m/'state.npz')] for m in b.ARMS}
    need(cfg==inputs(photo,base)[0],'input update')
    final = files(out)
    need(all(final[name]==digest for name,digest in lock['files'].items()) and
         final['selection.json']==sha(CHOICE),'sealed drift')
    write(out/'candidates.json',dict(id='E080',schema='E080.candidates.v1',status='cpu_verified',
          config=cfg,files=final,selection=sha(CHOICE),roles=stats,identical_files=same,
          parent_error=max(x['max_abs'] for x in parent['eyes']),dgr_contrast=dgr,opportunities=detail,
          selection_resource=lock['resource'],audit_resource=limits(),
          allow_after_native_check=bool(stats['guard']['moves'])))
    limits()
    print('sealed',sha(out/'candidates.json'))


def verify(out):
    doc = load(RECORD)
    need(doc['id']=='E080' and doc['schema']=='E080.candidates.v1' and doc['status']=='cpu_verified'
         and not (out/'failure.json').exists() and sha(out/'candidates.json')==sha(RECORD)
         and files(out)=={**doc['files'],'candidates.json':sha(RECORD)},'final lock')
    need(all(sha(c.ROOT/p)==h for p,h in doc['config']['code'].items()),'source')
    choice = load(CHOICE)
    need(sha(CHOICE)==doc['selection']==sha(out/'selection.json') and
         choice['files'].items()<=doc['files'].items() and doc['config']==choice['config'],'choice')
    need(set(doc['roles'])==set(b.ARMS) and doc['allow_after_native_check']==bool(doc['roles']['guard']['moves']),
         'roles and trigger')
    for role in b.ARMS:
        row = doc['roles'][role]
        proof = load(out/role/'diagnostic.json')
        need(row['diagnostic']==proof and proof['A']['ok'] and proof['B']['ok']
             and row['naive_error']<=TOL and field.validate(field.read(out/role/'state.npz'))==13580+row['moves'],
             'arm '+role)
    print('verified',sha(RECORD),len(doc['files']))


def run(stage,photo,base,out):
    need(out.name=='r399-lock' and out.parent.name=='E080','dedicated directory')
    need(not RECORD.exists(),'already closed')
    if stage=='select':
        need(not CHOICE.exists(),'already selected')
        out.mkdir(parents=True,exist_ok=False)
    else:
        need(stage=='audit' and CHOICE.is_file() and not (out/'failure.json').exists()
             and not (out/'candidates.json').exists(),'audit state')
    limits = Limits()
    try:
        (select if stage=='select' else audit)(photo,base,out,limits)
    except BaseException as e:
        frames = []
        t = e.__traceback__
        while t:
            frames.append((Path(t.tb_frame.f_code.co_filename).name,t.tb_lineno))
            t = t.tb_next
        write(out/'failure.json',dict(id='E080',schema='E080.failure.v1',stage=stage,
            status='aborted',error=type(e).__name__,frames=frames,elapsed_s=clock()-START+limits.prior,
            peak_bytes=prior.PROC.memory_info().peak_wset,training_allowed=False,
            allow_after_native_check=False,roles={},selection=sha(CHOICE) if CHOICE.is_file() else None,
            diagnostics={m:load(out/m/'diagnostic.json') for m in b.ARMS if (out/m/'diagnostic.json').exists()},
            files=files(out)))
        raise


if __name__=='__main__':
    args = sys.argv[1:]
    if len(args)==4 and args[0] in ('select','audit'):
        run(args[0],*map(Path,args[1:]))
    elif len(args)==2 and args[0]=='verify':
        verify(Path(args[1]))
    else:
        raise SystemExit('select A30 E076 NEW | audit A30 E076 RUN | verify RUN')
