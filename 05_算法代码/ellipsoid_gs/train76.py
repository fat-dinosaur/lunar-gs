"""E076 serial trainer. No access to survey data or scoring modules."""
from pathlib import Path
import sys
import random
import time
import subprocess
import train76_core as c
import numpy as np
from field import read,validate
from train76_core import (ARMS,CPU,PARAMS,LINE,SEED,N,HOME,REC,SHAPE,arrays,pack,load,write,sha,files,
                          geometry,need,same_ids,bounds,diff,compare,movement,checked,photos,visibility)


def first_gpu():
    row = subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
                                   '--format=csv,noheader,nounits'],text=True)
    return int(row.strip())


def reset():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def backend(out, photo):
    global torch, train
    need(first_gpu()>=1332,'GPU busy')
    import torch
    import train
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    reset()
    gs = train.load_graphdeco()
    orig = load(out/'cpu.json')['config']
    k = c.Rig(**orig['camera'])
    images,_,ok = photos(photo,k,orig['photo'])
    need(ok.sum((1,2)).tolist()==orig['loss_mask'],'loss area')
    cam = train.cameras(k,gs)
    return dict(rig=k,src=read(out/'base.npz'),cam=cam,images=images,ok=ok,
                info=dict(torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                          opencv=cv2.__version__,numpy=np.__version__,threads=torch.get_num_threads()))


def boundary():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    need(torch.cuda.mem_get_info()[0]>=512*2**20 and first_gpu()>=512,'device pressure, pause')
    torch.cuda.reset_peak_memory_stats()


def native(m):
    return {**{k:getattr(m,k).detach().cpu().numpy().copy() for k in PARAMS},
            **{k:v.copy() for k,v in m.meta.items()}}


def pristine(m):
    need(not m.opt.state and not any(p.grad is not None for p in m.params) and
         not bool(m.heat.any()) and not bool(m.seen.any()),'initial optimizer state')


def construct(k,src,state,delta,cls):
    """R370 restart parameter transfer on an already frozen CPU relocation."""
    same_ids(src,state)
    base = cls(k,src)
    dst = cls(k,state)
    mask = torch.as_tensor(delta!=0,device=base.p.device)
    with torch.no_grad():
        dst.a.copy_(base.a)
        dst.c.copy_(base.c)
        dst.p.copy_(base.p)
        dst.p[:,2].add_(torch.as_tensor(delta,dtype=base.p.dtype,device=base.p.device))
        dst.q[~mask] = base.q[~mask]
        dst.s[~mask] = base.s[~mask]
    pristine(dst)
    a,b = native(base), native(dst)
    need(np.array_equal(a['p'][:,:2],b['p'][:,:2]),'left centre')
    for key in PARAMS:
        need(np.isfinite(b[key]).all() and np.array_equal(a[key][delta==0],b[key][delta==0]),
             'nonmoving block '+key)
    for key in ('a','c',*LINE):
        need(np.array_equal(a[key],b[key]),'frozen block '+key)
    back = dst.export()
    for key in ('xyz','scale','quat'):
        need(np.allclose(back[key],state[key],atol=2.e-6,rtol=2.e-6),'restart '+key)
    return dst


def restore(k,src,data,cls):
    m = cls(k,src)
    with torch.no_grad():
        for key in PARAMS:
            v = getattr(m,key)
            v.copy_(torch.as_tensor(data[key],device=v.device,dtype=v.dtype))
    pristine(m)
    need(all(np.array_equal(data[key],v) for key,v in native(m).items()),'native reload')
    return m


def frame_diff(old,new):
    a,b = old['alpha'],new['alpha']
    x,y = old['z'],new['z']
    ok = lambda z,v: np.isfinite(z)&(z>0)&np.isfinite(v)&(v>0)&(v<=1)
    before,after = ok(x,a),ok(y,b)
    common = before&after
    mm = 1000.*np.abs(x[common].astype(float)-y[common].astype(float))
    return dict(delta=compare(old,new),both=int(common.sum()),before_only=int((before&~after).sum()),
                after_only=int((after&~before).sum()),above_0_1_mm=int((mm>.1).sum()),z_mm=c.dist(mm),
                half_before=int((before&(a>=.5)).sum()),half_after=int((after&(b>=.5)).sum()))


def pair_diff(out,prefix,new):
    return [frame_diff(arrays(out/(prefix+side+'.npz')),v) for side,v in zip(
        ('_view','_right'),new,strict=True)]


def render(m,cam):
    result = [m.read(x) for x in cam]
    for frame in result:
        need(set(frame)=={'image','alpha','z'} and
             all(np.isfinite(a).all() and a.shape==(m.k.height,m.k.width) for a in frame.values()),
             'frame')
    return result


def write_views(folder,phase,pair):
    for side,obj in zip(('_view','_right'),pair,strict=True):
        pack(folder/(phase+side+'.npz'),**obj)


def probe(photo,out):
    checked(out,'cpu')
    ctx = backend(out,photo)
    src,k = ctx['src'],ctx['rig']
    folder = out/'probe'
    folder.mkdir()
    base = train.Model(k,src)
    original = render(base,ctx['cam'])
    reproduction = pair_diff(out,'base',original)
    write_views(folder,'parent',original)
    pack(folder/'parent.npz',**native(base))
    write(folder/'parent.json',dict(views=reproduction,encoding=movement(k,src,base.export())))
    need(all(col['changed']==0 for v in reproduction for col in v['delta'].values()),'source DGR reload')
    overview = {}
    for arm in CPU:
        boundary()
        reset()
        path = out/'cpu'/arm
        state = read(path/'state.npz')
        step = arrays(path/'decision.npz')['delta']
        m = construct(k,src,state,step,train.Model)
        data = native(m)
        dp,ds = bounds(data['p'],data['s'])
        need(not (dp|ds)[step==0].any(),'source outside training bounds')
        pack(folder/(arm+'.npz'),bad=dp|ds,disp=dp,scale=ds,**data)
        overview[arm] = dict(d=int(dp.sum()),s=int(ds.sum()),either=int((dp|ds).sum()),
            native_d=[float(m.p[:,2].min().detach()),float(m.p[:,2].max().detach())],
            native_s=[float(m.s.min().detach()),float(m.s.max().detach())],
            encoding=movement(k,state,m.export()))
        del m
    failed = [a for a in CPU if overview[a]['either']]
    write(out/'probe.json',dict(files=files(out),failed=failed,arms=overview,env=ctx['info'],
                               parent=load(folder/'parent.json')))
    print('probe',sha(out/'probe.json'),failed,flush=True)


def check_native(m):
    state = native(m)
    need(all(np.isfinite(v).all() for v in state.values()),'nonfinite parameters')
    p,s = bounds(state['p'],state['s'])
    need(not (p|s).any(),'native bound')
    return state


def checkpoint(folder,phase,m,ctx):
    """E073 measurement convention, with sparse, persistent IDs instead of row renumbering."""
    src,cam,k = ctx['src'],ctx['cam'],ctx['rig']
    check_native(m)
    state = m.export()
    same_ids(src,state)
    pack(folder/(phase+'.npz'),**state)
    disk = read(folder/(phase+'.npz'))
    need(all(np.array_equal(v,disk[k]) for k,v in state.items()),'field disk')
    fresh = train.Model(k,disk)
    before,after = render(m,cam),render(fresh,cam)
    write_views(folder,phase+'_native',before)
    write_views(folder,phase,after)
    back = fresh.export()
    pack(folder/(phase+'_reload.npz'),**back)
    delta = [frame_diff(a,b) for a,b in zip(before,after,strict=True)]
    need(all(x['delta']['image']['mean']<.002 for x in delta),'DGR reload intensity')
    packed,shape = geometry(k,disk)
    pack(folder/(phase+'_project.npz'),**packed)
    return dict(shape=shape,photo=train.metrics(after,ctx['images'],ctx['ok']),reload=delta,
                reload_field=movement(k,disk,back),from_base=movement(k,src,disk),
                from_old_views=pair_diff(folder.parent,'base',after))


def ready(photo,out):
    probe_data = checked(out,'probe')
    guarded = bool(probe_data['failed'])
    if guarded:
        checked(out,'protected')
    variant = 'protected' if guarded else 'raw'
    origin = out/('protected' if guarded else 'cpu')
    ctx = backend(out,photo)
    need(ctx['info']==probe_data['env'],'runtime')
    k,src = ctx['rig'],ctx['src']
    (out/'ready').mkdir()
    starts = {}
    for arm in ARMS:
        boundary()
        reset()
        start = time.perf_counter()
        key = 'volume' if arm=='repeat' else arm
        state = read(origin/key/'state.npz')
        d = arrays(origin/key/'decision.npz')['delta']
        m = construct(k,src,state,d,train.Model)
        data = check_native(m)
        path = out/'ready'/(arm+'.npz')
        pack(path,**data)
        probed = arrays(out/'probe'/(key+'.npz'))
        zero = arrays(out/'probe/parent.npz')
        for name,value in data.items():
            exp = probed[name].copy()
            exp[d==0] = zero[name][d==0]
            need(np.array_equal(exp,value),'protected transfer '+name)
        folder = out/arm
        folder.mkdir()
        stage = checkpoint(folder,'init',m,ctx)
        stage.update(reencoding=movement(k,state,read(folder/'init.npz')),
                     seconds=round(time.perf_counter()-start,6),seed=SEED)
        write(folder/'init.json',stage)
        starts[arm] = stage
        print(arm,'ready',stage['seconds'],flush=True)
        del m
    need(sha(out/'ready/volume.npz')==sha(out/'ready/repeat.npz') and
         sha(out/'volume/init.npz')==sha(out/'repeat/init.npz'),'repeat not identical')
    compare = {other:c.compare(arrays(out/'ready/volume.npz'),arrays(out/'ready'/(other+'.npz')))
               for other in ('image','repeat')}
    write(out/'ready.json',dict(variant=variant,files=files(out),env=ctx['info'],
                                native_difference=compare,controller=c.controls(origin)))
    print('ready',sha(out/'ready.json'),variant,flush=True)


def fit(ctx,out,arm,summary):
    """One fresh Adam and RNG initialization. Do not transfer history or split."""
    k,src = ctx['rig'],ctx['src']
    folder = out/arm
    boundary()
    reset()
    start = time.perf_counter()
    model = restore(k,src,arrays(out/'ready'/(arm+'.npz')),train.Model)
    prev = read(folder/'init.npz')
    need(all(np.array_equal(v,prev[key]) for key,v in model.export().items()),'init mismatch')
    native_pair = render(model,ctx['cam'])
    need(all(cmp['delta'][k]['changed']==0 for cmp in pair_diff(folder,'init_native',native_pair)
             for k in ('alpha','image','z')),'initial rendering changed')
    im,ok = train.tensor(ctx['images']),train.tensor(ctx['ok'])
    trace = {k:[] for k in PARAMS}
    loss = []
    log = []
    for j in range(31):
        if j:
            value = float(model.train_step(ctx['cam'],im,ok))
            need(np.isfinite(value),'loss')
            loss.append(value)
            log.append([j,value])
        data = check_native(model)
        for name in PARAMS:
            trace[name].append(data[name])
    pack(folder/'trace.npz',step=np.arange(31),loss=np.asarray(loss),
         **{k:np.stack(v) for k,v in trace.items()})
    history = {}
    for name in PARAMS:
        state = model.opt.state[getattr(model,name)]
        need(int(state['step'].item())==30,'optimizer update count')
        for key,t in state.items():
            history[name+'_'+key] = t.detach().cpu().numpy()
    history.update(heat=model.heat.cpu().numpy(),seen=model.seen.cpu().numpy())
    need(all(np.isfinite(v).all() for v in history.values()),'optimizer not finite')
    pack(folder/'history.npz',**history)
    pack(folder/'end.npz',**data)
    final = checkpoint(folder,'final',model,ctx)
    final['from_init'] = movement(k,prev,read(folder/'final.npz'))
    torch.cuda.synchronize()
    elapsed = round(time.perf_counter()-start,6)
    stats = dict(method=arm,seed=SEED,optimizer='Adam',learning_rates=[g['lr'] for g in model.opt.param_groups],
                 betas=list(model.opt.param_groups[0]['betas']),eps=model.opt.param_groups[0]['eps'],
                 phases=dict(init=load(folder/'init.json'),final=final),changes=[],trace=log,
                 training_and_io_seconds=elapsed,max_reserved=torch.cuda.max_memory_reserved(),
                 max_allocated=torch.cuda.max_memory_allocated())
    write(folder/'stats.json',stats)
    write(folder/'trained.json',dict(files=files(folder),ready=sha(out/'ready.json'),
                                     native=sha(out/'ready'/(arm+'.npz')),variant=summary['variant']))
    print('trained',arm,'s',elapsed,'peak_mib',stats['max_reserved']/2**20,flush=True)


def train_all(photo,out,targets):
    summary = checked(out,'ready')
    ctx = backend(out,photo)
    need(ctx['info']==summary['env'],'changed backend')
    for arm in targets:
        need(arm in ARMS and not (out/arm/'trained.json').exists(),'new arm only')
        fit(ctx,out,arm,summary)


def control_diff(out,other):
    result = {}
    for name in ('init','final','trace','init_view','init_right','final_view','final_right'):
        x,y = (arrays(out/m/(name+'.npz')) for m in ('volume',other))
        result[name] = frame_diff(x,y) if 'alpha' in x and 'z' in x else compare(x,y)
    return result


def visibility_check(k,folder,initial,final,step,stored):
    """Diagnostic only. Never revise a proposal or DGR answer after the restart seal."""
    a,b = (visibility(c.rc.views(k,v)) for v in (initial,final))
    values = dict(init=a,final=b)
    output = {}
    for tag,x,y in (('after_encoding',stored,a),('after_training',a,b)):
        lost = c.visible(x)&~c.visible(y)
        output[tag] = dict(lost=int(lost.sum()),gained=int((~c.visible(x)&c.visible(y)).sum()),
                           moved_lost=int(((step!=0)&lost).sum()),diff=diff(x,y))
    if not folder.exists():
        pack(folder,**values)
    else:
        saved = arrays(folder)
        need(all(np.array_equal(saved[name],v) for name,v in values.items()),'visibility replay')
    return output


def seal(out):
    r = checked(out,'ready')
    cfg = load(out/'cpu.json')['config']
    root = out/('protected' if r['variant']=='protected' else 'cpu')
    cfg.update(variant=r['variant'],backend=r['env'],method=list(ARMS),reuse=False)
    expected = set(r['files'])|{'ready.json'}
    camera = c.Rig(**cfg['camera'])
    (out/'visibility').mkdir(exist_ok=True)
    stats = {}
    for arm in ARMS:
        folder = out/arm
        doc = load(folder/'trained.json')
        need(doc['ready']==sha(out/'ready.json') and doc['native']==sha(out/'ready'/(arm+'.npz'))
             and doc['variant']==cfg['variant'],'arm identity')
        for k,h in doc['files'].items():
            need(sha(folder/k)==h,'arm file changed')
        expected.update(arm+'/'+v for v in [*doc['files'],'trained.json'])
        s = load(folder/'stats.json')
        need(s['method']==arm and s['seed']==SEED and len(s['trace'])==30 and not s['changes'],'arm')
        a,b = read(folder/'init.npz'),read(folder/'final.npz')
        same_ids(a,b)
        need(len(b['id'])==N,'count')
        source = root/('volume' if arm=='repeat' else arm)
        step = arrays(source/'decision.npz')['delta']
        key = 'visibility/'+arm+'.npz'
        v = visibility_check(camera,out/key,a,b,step,arrays(source/'visibility.npz')['after'])
        expected.add(key)
        stats[arm] = dict(moved=int((step!=0).sum()),training_seconds=s['training_and_io_seconds'],
                          peak_reserved=s['max_reserved'],peak_allocated=s['max_allocated'],
                          cpu_diagnostic=v)
        print(arm,'CPU visibility checked',flush=True)
    vf = arrays(out/'volume/init_view.npz')
    action = {label:frame_diff(arrays(out/name),vf)
              for label,name in [('keep','keep/init_view.npz'),('original','base_view.npz')]}
    action['moved'] = stats['volume']['moved']
    action['n'] = N
    action['effect'] = bool(action['moved']*100>=N and action['keep']['above_0_1_mm']>0)
    contrast = {arm:control_diff(out,arm) for arm in ('image','repeat')}
    inventory = files(out)
    need(inventory.keys()==expected,'unregistered artifact')
    write(out/'predictions.json',dict(config=cfg,files=inventory,stats=stats,action=action,contrast=contrast))
    print('predictions',sha(out/'predictions.json'),len(inventory),flush=True)


if __name__=='__main__':
    actions = {'cpu':(3,c.cpu),'probe':(2,probe),'protect':(1,c.protect),'ready':(2,ready),
               'seal':(1,seal)}
    args = sys.argv[1:]
    if len(args)>=4 and args[0]=='train':
        train_all(Path(args[1]),Path(args[2]),args[3:])
    elif args and args[0] in actions and len(args)==1+actions[args[0]][0]:
        actions[args[0]][1](*map(Path,args[1:]))
    else:
        raise SystemExit('cpu A30 ZER NEW | probe A30 RUN | protect RUN | ready A30 RUN | '
                         'train A30 RUN ARM [...] | seal RUN')
