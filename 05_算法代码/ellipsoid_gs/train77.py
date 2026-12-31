"""E077. Serial reinitialisation and training. Keep the E076 optimiser, checkpoints and DGR."""
from pathlib import Path
import os
import sys
import time

import train77_core as u
from train77_core import c, ROLES, FAMILIES, need, read, arrays, load, write, pack, sha, files, copy
import numpy as np
import psutil
import train76 as tr

INIT = ('init.npz','init_native_view.npz','init_native_right.npz','init.json')


def resources(cold=False):
    need(psutil.virtual_memory().available>=3*2**30,'RAM pressure')
    need(tr.first_gpu()>=(1332 if cold else 768),'device pressure')


def backend(out,photo):
    resources(True)
    need(os.environ.get('NVIDIA_TF32_OVERRIDE')=='0','TF32 override')
    ctx = tr.backend(out,photo)
    need(ctx['info']==load(out/'cpu.json')['config']['backend'] and ctx['info']['threads']==1
         and not tr.torch.backends.cuda.matmul.allow_tf32 and not tr.torch.backends.cudnn.allow_tf32,
         'E076 runtime')
    return ctx


def visibility(k,folder,phase,old,step):
    # Recompute from both written fields. These CPU diagnostic shares never replace DGR pixels.
    moving = step!=0
    vs = [c.visibility(c.rc.views(k,read(folder/(phase+key+'.npz')))) for key in ('','_reload')]
    pack(folder/(phase+'_visibility.npz'),export=vs[0],reload=vs[1])
    return dict(export=u.losses(old,vs[0],moving),reload=u.losses(old,vs[1],moving),
                shift=c.diff(*vs))


def init_one(ctx,out,name,src,step,state,old):
    start = time.perf_counter()
    k = ctx['rig']
    tr.boundary()
    tr.reset()
    m = tr.construct(k,src,state,step,tr.train.Model)
    native = tr.native(m)
    pack(out/'ready'/(name+'.npz'),**native)
    dp,ds = c.bounds(native['p'],native['s'])
    if (dp|ds).any():
        write(out/'bound_failure.json',dict(arm=name,d=int(dp.sum()),s=int(ds.sum()),
                                           moving=int(((dp|ds)&(step!=0)).sum())))
        raise ValueError('native bounds')
    tr.check_native(m)
    tr.pristine(m)
    folder = out/name
    folder.mkdir()
    stats = tr.checkpoint(folder,'init',m,ctx)
    back = read(folder/'init.npz')
    stats.update(seed=c.SEED,reencoding=c.movement(k,state,back),
                 seconds=time.perf_counter()-start,empty=True)
    write(folder/'init.json',stats)
    visibility_check = visibility(k,folder,'init',old,step)
    result = dict(visible=visibility_check, seconds=time.perf_counter()-start,
                  d_range=[float(f(native['p'][:,2])) for f in (min,max)],
                  log_range=[float(f(native['s'])) for f in (np.min,np.max)],
                  physical=u.excess(k,src,back,step))
    write(folder/'diagnostics.json',result)
    need(not any(visibility_check[key]['moved_invisible'] for key in ('export','reload')),
         'moved visibility changed on replay')
    # Native limits are authoritative. Report and isolate even a new floating point boundary effect.
    need(not any(result['physical']['moved']+result['physical']['new']),'new bound after reload')
    print('ready',name,int(np.count_nonzero(step)),flush=True)
    return result


def ready(photo,out):
    cpu = u.checked(out,'cpu')
    need(not cpu['failed'] and set(files(out))==set(cpu['files'])|{'cpu.json'},'CPU inventory')
    ctx = backend(out,photo)
    k,src = ctx['rig'],ctx['src']
    (out/'ready').mkdir()
    parent = tr.train.Model(k,src)
    views = tr.render(parent,ctx['cam'])
    ref = tr.pair_diff(out,'base',views)
    need(all(x['changed']==0 for d in ref for x in d['delta'].values()),'original DGR views')
    pack(out/'parent.npz',**tr.check_native(parent))
    del parent
    old = arrays(out/'cpu/keep/visibility.npz')['before']
    stats = {}
    for name in ROLES:
        resources()
        folder = out/'cpu'/name
        step = arrays(folder/'decision.npz')['delta']
        stats[name] = init_one(ctx,out,name,src,step,read(folder/'state.npz'),old)
    eq = u.equivalent(out)
    need(all(eq[a+'_legacy']=='keep' for a in FAMILIES),'legacy vs keep')
    n = cpu['arms']['plane_joint']['moved']
    mapping,orders = u.schedule(eq,n)
    write(out/'ready.json',dict(files=files(out),variant='raw',env=ctx['info'],equivalent=eq,
              mapping=mapping,orders=orders,seed=c.SEED,steps=30,arms=stats,old=ref,
              stopped=not orders,plane_moves=n,config_cpu=sha(out/'cpu.json')))
    print('ready seal',sha(out/'ready.json'),eq,mapping,flush=True)


def source_role(role):
    return 'keep' if role in ('keepA','keepB') else role


def execute(out,ctx,plan,b,role):
    tag = f'b{b}_{role}'
    origin = source_role(role)
    path = out/tag
    path.mkdir()
    copy(out/'ready'/(origin+'.npz'),out/'ready'/(tag+'.npz'))
    for name in INIT:
        copy(out/origin/name,path/name)
    # fit creates its own Model, reset(), restore(), checks init views, writes all 31 states.
    tr.fit(ctx,out,tag,plan)
    return sha(path/'trained.json')


def blocks(photo,out,first,end):
    r = u.checked(out,'ready')
    need(0<=first<end<=len(r['orders'])==8,'block range')
    for b in range(first):
        need(load(out/f'b{b}.json')['order']==r['orders'][b],'block gap')
    ctx = backend(out,photo)
    for b in range(first,end):
        name = f'b{b}'
        order = r['orders'][b]
        times,documents = [],{}
        for role in order:
            resources()
            mark = out/(name+'_'+role)/'trained.json'
            timer = out/(name+'_'+role)/'clock.json'
            if timer.exists():
                stored = load(timer)
                need(stored['sha']==sha(mark) and stored['role']==role and stored['block']==b and
                     stored['prior']==list(documents.values()),'partial block')
            else:
                t = time.perf_counter_ns()
                sig = execute(out,ctx,r,b,role)
                stored = dict(ns=[t,time.perf_counter_ns()],sha=sig,role=role,block=b,
                              prior=list(documents.values()))
                write(timer,stored)
            times.append(stored['ns'])
            documents[role] = stored['sha']
        need(all(x[0]<x[1] for x in times) and all(x[1]<y[0] for x,y in zip(times,times[1:])),
             'arm chronology')
        write(out/(name+'.json'),dict(order=order,times_ns=times,trained=documents,
              ready=sha(out/'ready.json'),previous=sha(out/f'b{b-1}.json') if b else None))
        print('block',b,sha(out/(name+'.json')),flush=True)


def inspect_fit(out,b,r,doc,role,k,old):
    key = f'b{b}_{role}'
    src = source_role(role)
    folder = out/key
    marker = load(folder/'trained.json')
    sig = sha(folder/'trained.json')
    i = doc['order'].index(role)
    clock = load(folder/'clock.json')
    need(clock==dict(ns=doc['times_ns'][i],sha=sig,role=role,block=b,
                     prior=[doc['trained'][p] for p in doc['order'][:i]]),'order chain')
    need(sha(out/'ready'/(key+'.npz'))==marker['native']==r['files']['ready/'+src+'.npz']
         and marker['ready']==doc['ready'] and sig==doc['trained'][role],'training chain')
    need(all(sha(folder/f)==h for f,h in marker['files'].items()) and
         all(marker['files'][f]==r['files'][src+'/'+f] for f in INIT),'training digest')
    s = load(folder/'stats.json')
    need(s['method']==key and s['seed']==c.SEED and not s['changes'] and len(s['trace'])==30,
         'training configuration')
    first = arrays(out/'ready'/(src+'.npz'))
    last = arrays(folder/'end.npz')
    trace = arrays(folder/'trace.npz')
    need(np.array_equal(trace['step'],np.arange(31)) and
         np.array_equal(trace['loss'],np.asarray(s['trace'])[:,1]),'trace')
    for p in c.PARAMS:
        need(np.array_equal(trace[p][0],first[p]) and np.array_equal(trace[p][-1],last[p])
             and np.isfinite(trace[p]).all(),'endpoint '+p)
    for field in ('final.npz','final_reload.npz'):
        c.same_ids(read(out/'base.npz'),read(folder/field))
    step = arrays(out/'cpu'/src/'decision.npz')['delta']
    v = visibility(k,folder,'final',old,step)
    initial = arrays(out/src/'init_visibility.npz')['export']
    final = arrays(folder/'final_visibility.npz')['export']
    return dict(train_seconds=s['training_and_io_seconds'],peak_reserved=s['max_reserved'],
                first=s['trace'][0][1],last=s['trace'][-1][1],visibility=v,
                from_init=u.losses(initial,final,step!=0),moved_rank=s['phases']['final']['from_init']['rank'],
                centre_mm=s['phases']['final']['from_init']['world_shift_mm'],
                reload_z_mm=[x['z_mm'] for x in s['phases']['final']['reload']])


def contrast(out,left,right,phase):
    return tr.pair_diff(out/left,phase,[arrays(out/right/(phase+side+'.npz'))
                                       for side in ('_view','_right')])


def seal(out):
    r = u.checked(out,'ready')
    cpu = load(out/'cpu.json')
    cfg = cpu['config']
    k = c.Rig(**cfg['camera'])
    old = arrays(out/'cpu/keep/visibility.npz')['before']
    eq = u.equivalent(out)
    need(eq==r['equivalent'] and u.schedule(eq,r['plane_moves'])==(r['mapping'],r['orders']),'plan')
    initial = {}
    for a in ROLES:
        info = cpu['arms'][a]
        initial[a] = dict(moved=info['moved'],visibility=info['visibility'],equivalent=eq[a],
                          relative_keep=contrast(out,'keep',a,'init'),
                          relative_base=tr.pair_diff(out,'base',[arrays(out/a/('init'+s+'.npz'))
                                                            for s in ('_view','_right')]))
    previous = None
    history = []
    inventory = set(r['files'])|{'ready.json'}
    for b,order in enumerate(r['orders']):
        marker = out/f'b{b}.json'
        block = load(marker)
        need(block['order']==order and block['ready']==sha(out/'ready.json') and block['previous']==previous,
             'block schedule')
        previous = sha(marker)
        inventory.add(marker.name)
        stats = {}
        for role in order:
            stats[role] = inspect_fit(out,b,r,block,role,k,old)
            key = f'b{b}_{role}'
            inventory.add('ready/'+key+'.npz')
            inventory.update(key+'/'+f for f in [*load(out/key/'trained.json')['files'],
                                                  'clock.json','trained.json','final_visibility.npz'])
        relative = contrast(out,f'b{b}_keepA',f'b{b}_keepB','final')
        history.append(dict(order=order,block_sha256=previous,stats=stats,within_keep=relative))
        print('verified',b,flush=True)
    need(not (out/'predictions.json').exists(),'already sealed')
    disk = files(out)
    need(set(disk)==inventory,'unexpected artifacts')
    n = initial['plane_joint']['moved']
    effects = dict(plane100=n>=100 and not initial['plane_joint']['visibility']['moved_invisible'],
                   changed=initial['plane_joint']['relative_keep'][0]['above_0_1_mm'],
                   selection={a:initial[a+'_joint']['moved']>initial[a+'_stable']['moved']
                              and eq[a+'_joint']!=eq[a+'_stable'] for a in FAMILIES})
    write(out/'predictions.json',dict(config=cfg,files=disk,initial=initial,action=effects,
              equivalent=eq,mapping=r['mapping'],orders=r['orders'],stopped=r['stopped'],blocks=history))
    print('sealed',sha(out/'predictions.json'),len(disk),effects)


if __name__=='__main__':
    args = sys.argv[1:]
    if args[:1]==['cpu'] and len(args)==5:
        u.cpu(*map(Path,args[1:]))
    elif args[:1]==['ready'] and len(args)==3:
        ready(*map(Path,args[1:]))
    elif args[:1]==['train'] and len(args)==5:
        blocks(*map(Path,args[1:3]),*map(int,args[3:]))
    elif args[:1]==['seal'] and len(args)==2:
        seal(Path(args[1]))
    else:
        raise SystemExit('cpu A30 E076 R380 NEW | ready A30 RUN | train A30 RUN FIRST END | seal RUN')
