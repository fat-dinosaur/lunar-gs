"""Synthetic checks before locking; read-only CPU proof after sealing."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import train77 as app
from train77 import u, c, tr, arrays, sha, load, write, pack, need, files, read
import numpy as np


def combinatorial():
    eq = dict(zip(u.ROLES,u.ROLES,strict=True))
    for a in u.FAMILIES:
        eq[a+'_legacy'] = 'keep'
    assert u.schedule(eq,0)==({},[])
    mapping,orders = u.schedule(eq,1)
    assert tuple(mapping.values())==u.ORDER and all(sorted(s)==sorted(u.ORDER) for s in orders)
    eq.update(plane_joint='plane_local3',plane_stable='plane_local3',
              thin_joint='keep',thin_stable='plane_local3')
    mapping,orders = u.schedule(eq,2)
    assert list(mapping.values())==['keepA','keepB','plane_joint','plane_joint','keepA','plane_joint']
    assert len(orders)==8 and all(sorted(s)==sorted(u.ORDER[:3]) for s in orders)
    # A single visible pixel. Alone each gets .4. Together both get .8.
    s = object.__new__(u.vis.Selector)
    s.size,s.idx,s.source = 2,np.arange(2),dict(id=np.array([27,96]))
    def row(j):
        return u.vis.Row(np.ones(1),np.log([.4]),np.array([0]),np.array([j]),np.log([2.]))
    s.rows = [(row(1),row(1)),(row(0),row(0))]
    extra = u.help_test(s,np.zeros(2,bool),np.ones(2,bool))
    assert extra['mutual']==[[27,96]] and all(x['alone']['failed']==[x['id']] for x in extra['added'])
    assert not u.equal(dict(p=np.array([0.])),dict(p=np.array([1.e-15])))
    assert not u.equal(dict(p=np.array([0.])),dict(p=np.array([0.],np.float32)))


def artificial():
    combinatorial()
    import torch
    import train
    sys.path.insert(0,str(c.EX/'reviews/R370'))
    import handoff as f
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tr.train = SimpleNamespace(Model=f.CPUModel,metrics=train.metrics,tensor=f.cpu)
    tr.boundary = lambda: None
    tr.torch = SimpleNamespace(manual_seed=torch.manual_seed,as_tensor=torch.as_tensor,
        no_grad=torch.no_grad,cuda=SimpleNamespace(synchronize=lambda:None,max_memory_reserved=lambda:0,
                                                  max_memory_allocated=lambda:0))
    tr.reset()
    k,source,left,right,vl,vr,_,_ = f.fixture('restart')
    src = f.CPUModel(k,source).export()
    images,masks = np.stack((left,right)),np.stack((vl,vr))
    ctx = dict(rig=k,src=src,cam=[f.camera(k,i) for i in (0,1)],images=images,ok=masks)
    old = c.visibility(c.rc.views(k,src))
    state,d,*_ = c.arm_data(k,src,images,masks,'volume',old)
    assert d['delta'].any()
    with TemporaryDirectory(dir=u.HOME) as tmp:
        root = Path(tmp)
        pack(root/'base.npz',**src)
        tr.write_views(root,'base',tr.render(f.CPUModel(k,src),ctx['cam']))
        (root/'ready').mkdir()
        for role in u.ROLES:
            case = role in ('plane_joint','thin_joint','thin_stable')
            target = state if case else src
            step = d['delta'] if case else np.zeros_like(d['delta'])
            x = root/'cpu'/role
            x.mkdir(parents=True)
            pack(x/'state.npz',**target)
            pack(x/'decision.npz',delta=step)
            app.init_one(ctx,root,role,src,step,target,old)
        eq = u.equivalent(root)
        assert eq['plane_joint']==eq['thin_joint']==eq['thin_stable']=='plane_joint'
        mapping,orders = u.schedule(eq,1)
        order = orders[0]
        plan = dict(files=files(root),variant='raw')
        write(root/'ready.json',plan)
        doc = dict(ready=sha(root/'ready.json'),trained={},times_ns=[],order=order)
        for role in order:
            t = app.time.perf_counter_ns()
            sig = app.execute(root,ctx,plan,0,role)
            ns = [t,app.time.perf_counter_ns()]
            write(root/('b0_'+role)/'clock.json',dict(ns=ns,role=role,block=0,sha=sig,
                                                      prior=list(doc['trained'].values())))
            doc['trained'][role] = sig
            doc['times_ns'].append(ns)
            app.inspect_fit(root,0,plan,doc,role,k,old)
        assert len(doc['trained'])==3
        # One changed native value must veto folding even when the CPU field is identical.
        path = root/'ready/thin_joint.npz'
        x = arrays(path)
        x['p'][0,0] += 1
        with path.open('wb') as handle:
            np.savez(handle,**x)
        assert u.equivalent(root)['thin_joint']=='thin_joint'
    assert not torch.cuda.is_initialized()
    print('synthetic OK: 11 roles, 3 real CPU fixtures x 30, mutual, zero, tie, corruption')


def verify(root):
    lock = c.REC/'E077/predictions.json'
    need(sha(root/'predictions.json')==sha(lock),'public seal')
    p = load(lock)
    need(files(root)=={**p['files'],'predictions.json':sha(lock)},'inventory')
    r = u.checked(root,'ready')
    k = c.Rig(**p['config']['camera'])
    src = read(root/'base.npz')
    old = c.visibility(c.rc.views(k,src))
    for role in u.ROLES:
        folder = root/'cpu'/role
        delta = arrays(folder/'decision.npz')['delta']
        state = c.rc.transport(k,src,delta)
        need(u.equal(state,read(folder/'state.npz')),'transport')
        v = c.visibility(c.rc.views(k,state))
        need(np.array_equal(v,arrays(folder/'visibility.npz')['after'])
             and u.losses(old,v,delta!=0)==p['initial'][role]['visibility'],'shares')
        c.movement(k,src,state,delta)
    eq = u.equivalent(root)
    need(eq==p['equivalent']==r['equivalent'] and
         u.schedule(eq,r['plane_moves'])==(p['mapping'],p['orders']),'equivalence')
    print('verified',sha(lock),len(p['files']),len(eq))


if __name__=='__main__':
    if len(sys.argv)==1:
        artificial()
    elif len(sys.argv)==2:
        verify(Path(sys.argv[1]))
    else:
        raise SystemExit('verify77.py [RUN]')
