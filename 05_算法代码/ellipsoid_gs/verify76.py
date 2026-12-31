"""E076. CPU-only synthetic chain and read-only replay from already sealed photo inputs."""
import sys
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import train76_core as c
import numpy as np
import train76 as tr
from field import KEYS, read


def verify(photo,root):
    lock = c.checked(root,'cpu')
    cfg = lock['config']
    k = c.Rig(**cfg['camera'])
    images,masks,_ = c.photos(photo,k,cfg['photo'])
    src = read(root/'base.npz')
    before = c.visibility(c.rc.views(k,src))
    for name in c.CPU:
        path = root/'cpu'/name
        state,d,after,counts = c.arm_data(k,src,images,masks,name,before)
        same(state,read(path/'state.npz'))
        same(d,c.arrays(path/'decision.npz'))
        same(dict(before=before,after=after),c.arrays(path/'visibility.npz'))
        c.need(counts==lock['arms'][name]['details'],'CPU counts')
        if (root/'protected.json').exists():
            bad = c.arrays(root/'probe'/(name+'.npz'))['bad']
            state,d,v,history = c.guard(k,src,d,bad)
            path = root/'protected'/name
            same(state,read(path/'state.npz'))
            same(d,c.arrays(path/'decision.npz'))
            same(dict(before=before,after=v),c.arrays(path/'visibility.npz'))
            c.need(c.load(path/'done.json')['details']['rounds']==history,'cascade')
        print(name,'CPU exact',flush=True)


def same(a,b):
    c.need(set(a)==set(b),'keys')
    for k in a:
        c.need(a[k].dtype==b[k].dtype and a[k].shape==b[k].shape,'dtype/shape')
        np.testing.assert_array_equal(a[k],b[k])


def artificial():
    import torch
    import train
    sys.path.insert(0,str(c.EX/'reviews/R370'))
    import handoff as f
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tr.torch = torch
    tr.train = SimpleNamespace(Model=f.CPUModel,metrics=train.metrics,tensor=f.cpu)
    tr.boundary = lambda:None
    tr.torch = SimpleNamespace(manual_seed=torch.manual_seed,as_tensor=torch.as_tensor,
        no_grad=torch.no_grad,cuda=SimpleNamespace(synchronize=lambda:None,max_memory_reserved=lambda:0,
                                                  max_memory_allocated=lambda:0))
    tr.reset()
    k,source,left,right,vl,vr,_,_ = f.fixture('restart')
    src = f.CPUModel(k,source).export()
    images,masks = np.stack((left,right)),np.stack((vl,vr))
    vis = c.visibility(c.rc.views(k,src))
    base = tr.native(f.CPUModel(k,src))
    with TemporaryDirectory(dir=c.HOME) as temp:
        root = Path(temp)
        ctx = dict(rig=k,src=src,cam=[f.camera(k,i) for i in (0,1)],images=images,ok=masks)
        tr.write_views(root,'base',tr.render(f.CPUModel(k,src),ctx['cam']))
        for arm in c.CPU:
            folder = root/'cpu'/arm
            folder.mkdir(parents=True)
            state,d,v,metrics = c.arm_data(k,src,images,masks,arm,vis)
            c.record(folder,k,src,state,d,v,vis,metrics,c.time.perf_counter())
            m = tr.construct(k,src,state,d['delta'],f.CPUModel)
            native = tr.check_native(m)
            if arm=='keep':
                same(base,native)
            else:
                assert d['delta'].any()
            if arm=='volume':
                a = d
                (root/'ready').mkdir()
                c.pack(root/'ready/volume.npz',**native)
                ready = root/'volume'
                ready.mkdir()
                init = tr.checkpoint(ready,'init',m,ctx)
                c.write(ready/'init.json',init)
                c.write(root/'ready.json',{})
                tr.fit(ctx,root,'volume',dict(variant='raw'))
                trace = c.arrays(ready/'trace.npz')
                assert trace['p'].shape==(31,3,3) and trace['loss'].shape==(30,)
                for key in c.PARAMS:
                    np.testing.assert_array_equal(trace[key][0],native[key])
                    assert not np.array_equal(trace[key][0],trace[key][-1])
                c.same_ids(read(ready/'init.npz'),read(ready/'final.npz'))
                tr.visibility_check(k,root/'post.npz',read(ready/'init.npz'),
                                    read(ready/'final.npz'),d['delta'],v)
        c.controls(root/'cpu')
    # One bound rejection followed by two rounds of newly invisible kernels.
    assert np.all(a['delta']!=0)
    steps = iter(([1.,.3,.8],[1.,1.,.2],[1.,1.,1.]))
    def simulate(*args):
        return (dict(visibility=np.asarray(next(steps))),dict(visibility=np.ones(3)))
    s,r,_,hist = c.guard(k,src,a,np.array([True,False,False]),renderer=simulate)
    same(src,s)
    assert hist==[1,1] and r['round'].tolist()==[0,1,2]
    p = np.array([[0,0,48.],[0,0,396.],[0,0,47.99],[0,0,396.01]])
    s = np.array([[-11,-2,-1.5],[-1.5,-10,-11],[-11.01,-4,-3],[-1,-1.5,-2]])
    for test in c.bounds(p,s):
        assert test.tolist()==[False,False,True,True]
    assert not torch.cuda.is_initialized()
    print('synthetic OK, 30 steps, 5 trainable parameter groups, sparse IDs, staged rollback')


if __name__=='__main__':
    if len(sys.argv)==1:
        artificial()
    elif len(sys.argv)==3:
        verify(*map(Path,sys.argv[1:]))
    else:
        raise SystemExit('verify76.py [A30 RUN]')
