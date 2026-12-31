"""R377 无答案预测、场重读与事后计数。仅生成锁定的人工双目。"""
from dataclasses import asdict
from pathlib import Path
import csv
import hashlib
import json
import sys
import tempfile
import numpy as np

from artificial import CAM, HERE, cases, render, field, make, ANCHOR, PAIRS, tag
from independent import oracle
import propose78 as m


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,obj):
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,indent=1,sort_keys=True,allow_nan=False,ensure_ascii=False)
        f.write('\n')


def dump(path,rows):
    with path.open('x',encoding='utf8',newline='\n') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def coordinates(scene,idx):
    v = scene['xyz'][idx:idx+1].astype(float)
    x,y = CAM.project(v)[0]
    return [float(x),float(y),float(CAM.fx*CAM.base/v[0,2])]


def predict(images,state,ident,folder):
    """所有臂共用几何和原始像素；本函数不接收真值、名称、序号或评分掩膜。"""
    folder.mkdir()
    p = m.propose(CAM,images,state,replace_id=ident)
    tape = m.screen(p)
    twin = m.screen_twin(CAM,p)
    source = folder/'before.npz'
    np.savez(source,**state)
    original = render(CAM,state,.2)
    np.testing.assert_allclose(tape.keep,original,atol=1.e-9,rtol=0)
    tape_err = max(float(abs(getattr(tape,k)-getattr(twin,k)).max())
                   for k in ('keep','empty','x','back'))
    assert tape_err < 1.e-9
    source_error = np.abs(images-original)
    meta = dict(anchor=p.anchor,peaks=p.peaks,old_d=p.old_d,n=len(p.ds),
                old_order=None if ident is None else p.frozen.order(state['xyz'][p.old_index,2],ident),
                order_support=np.unique(p.order).tolist(),start_sha=sha(source),
                image_sha=hashlib.sha256(images.tobytes()).hexdigest(),
                before_sse=float(np.sum(source_error**2)),tape_gap=tape_err,outputs={})
    # 全部 195 颗的合成恒等式。独立按深度重排全场，比较实际两幅图。
    worst = 0.
    maximum_solver = 0.
    delta = m._even(images-tape.empty)
    xx,bb = m._even(tape.x),m._even(tape.back)
    fit = m.triangle(delta,xx,bb)
    for i in range(len(p.ds)):
        j = int(p.order[i])
        _,_,cost = oracle.solve(delta,xx[i],bb[i],m.CAP)
        maximum_solver = max(maximum_solver,abs(float(fit.sse[i])-cost))
        # 固定非零探针，不让拟合出的零质量掩盖排序错误。
        aa,gray = float(np.float32(.7)),float(np.float32(.37))
        new = {k:v[i:i+1] for k,v in p.geometry.items()}
        new.update(alpha=np.array([aa]),gray=np.array([gray]),id=np.array([p.next_id]),
                   parent=np.array([p.parent]),born=np.array([1]))
        trial = {k:np.concatenate((p.rest[k],new[k])) for k in field.KEYS}
        predicted = p.frozen.insert(j,p.stamp[i],aa,aa*gray)
        dense = render(CAM,trial,.2)
        worst = max(worst,float(abs(predicted-dense).max()))
    assert worst < 1.e-9 and maximum_solver < 1.e-9
    meta.update(probe_render_error=worst,solver_sse_gap=maximum_solver)
    for mode in m.METHODS:
        decision = m.decide(twin if mode=='screen' else tape,images,method=mode)
        out = m.writeback(p,decision)
        path = folder/(mode+'.npz')
        np.savez(path,**out)
        loaded = field.read(path)
        for k in field.KEYS:
            np.testing.assert_array_equal(out[k],loaded[k])
        cov = field.covariance(loaded['quat'].astype(float),loaded['scale'].astype(float))
        minimum = np.linalg.eigvalsh(cov).min()
        assert minimum > 0 and np.all((loaded['scale']>=np.exp(-11)) &
                                      (loaded['scale']<=np.exp(-1.5)))
        changed = decision.action in ('birth','replace')
        submitted = None
        retained = None
        proposal = None
        order = None
        if decision.index>=0:
            proposal = coordinates(p.geometry,decision.index)
            order = int(p.order[decision.index])
        expected = tape.keep
        if changed:
            i = decision.index
            submitted = coordinates(loaded,len(loaded['id'])-1)
            assert loaded['parent'][-1]==p.parent and loaded['id'][-1]==p.next_id
            assert loaded['alpha'][-1]>m.WEAK
            assert len(loaded['id'])==len(state['id'])+int(ident is None)
            for k in field.KEYS:
                np.testing.assert_array_equal(loaded[k][:-1],p.rest[k])
            expected = p.frozen.insert(order,p.stamp[i],decision.a,decision.a*decision.gray)
        else:
            assert sha(source)==sha(path)
            if ident is not None:
                retained = coordinates(loaded,p.old_index)
        actual = render(CAM,loaded,.2)
        replay = abs(actual-m.render(CAM,loaded,.2)).max()
        analytic = abs(actual-expected).max()
        assert max(replay,analytic) < 1.e-9
        err = abs(actual-images)
        object_info = None
        if changed:
            object_info = {k:loaded[k][-1].tolist() for k in field.KEYS}
        meta['outputs'][mode] = dict(decision=asdict(decision),order=order,
            proposed=proposal,after=submitted or retained,output_sha=sha(path),
            min_eigen=float(minimum),n_after=len(loaded['id']),new_kernel=object_info,
            reloaded_max_gap=float(replay),analytic_max_gap=float(analytic),
            sse=float(np.sum(err**2)),odd_sse=float(np.sum(err[:,1::2]**2)),
            max_abs=float(err.max()))
    return meta


def lock(root):
    root.mkdir(parents=True,exist_ok=False)
    inputs = cases()
    packets = {}
    for i,(name,images,state,ident,_) in enumerate(inputs):
        packets[name] = predict(images,state,ident,root/f'{i:02d}')
        print(i+1,'prediction and reload complete',flush=True)
    packet = json.dumps(packets,allow_nan=False,sort_keys=True).encode('utf8')
    np.savez(root/'predictions.npz',packet=np.frombuffer(packet,dtype='u1'))


def error(x,target):
    if x is None or target is None:
        return None,None
    return float(np.linalg.norm(np.subtract(x[:2],target[:2]))),float(abs(x[2]-target[2]))


def score(root,dest):
    file = root/'predictions.npz'
    with np.load(file,allow_pickle=False) as pack:
        packets = json.loads(pack['packet'].tobytes().decode('utf8'))
    inputs = cases()
    assert set(packets)=={r[0] for r in inputs}
    rows,stages = [],[]
    for i,(name,images,state,ident,target) in enumerate(inputs):
        p = packets[name]
        folder = root/f'{i:02d}'
        assert p['image_sha']==hashlib.sha256(images.tobytes()).hexdigest()
        assert p['start_sha']==sha(folder/'before.npz')
        truth = target is not None
        old = coordinates(state,ident) if ident is not None else None
        old_xy,old_d = error(old,target)
        close = bool(truth and np.linalg.norm(np.subtract(p['anchor'],target[:2]))<=1.)
        hit = bool(close and min(abs(target[2]-d) for d in np.arange(48.,80.1,.5))<=1.)
        top = bool(close and any(abs(target[2]-d)<=1. for d in p['peaks']))
        local = bool(close and ident is not None and min(abs(target[2]-d) for d in
                     np.arange(48.,80.1,.5) if abs(d-p['old_d'])<=4.00001)<=1.)
        stages.append(dict(name=name,object=int(truth),anchor_u=p['anchor'][0],anchor_v=p['anchor'][1],
                       target_d=None if not truth else target[2],old_d=p['old_d'],
                       top3=' '.join(map(str,p['peaks'])),top3_near=int(top),full_near=int(hit),
                       local_near=int(local) if ident is not None else None,n_orders=len(p['order_support']),
                       probe_max=p['probe_render_error'],solver_max=p['solver_sse_gap'],screen_max=p['tape_gap']))
        for mode in m.METHODS:
            a = p['outputs'][mode]
            q = a['decision']
            assert sha(folder/(mode+'.npz'))==a['output_sha']
            selected_xy,selected_d = error(a['proposed'],target)
            xy,d = error(a['after'],target)
            moved = q['reason']=='accept'
            old_ok = bool(old_d is not None and max(old_d,old_xy)<=1.)
            # 旧核未被删，alpha 未变。无目标仅无新增才通过。
            ok = bool(d is not None and max(d,xy)<=1.) if truth else not moved
            rows.append(dict(name=name,method=mode,object=int(truth),action=q['action'],
                  reason=q['reason'],has_near=int(hit),near_top3=int(top),old_ok=int(old_ok),
                  selected_ok=int(selected_d is not None and max(selected_xy,selected_d)<=1.),
                  success=int(ok),new=int(moved),wrong_write=int(moved and not ok),
                  absent=int(truth and a['after'] is None),unrecovered=int(truth and not ok),
                  protected=int(ok and old_ok),damaged=int(not ok and old_ok),
                  corrected=int(ident is not None and not old_ok and ok),
                  old_d_error=old_d,selected_d_error=selected_d,after_d_error=d,after_xy_error=xy,
                  order_before=p['old_order'],order_proposed=a['order'],alpha=q['a'],gray=q['gray'],
                  rivals=q['unresolved'] if mode in ('guard','screen') else None,
                  min_margin=q['worst_margin'] if mode in ('guard','screen') else None,
                  empty_train=q['empty_sse'],keep_train=q['keep_sse'],refit_train=q['refit_sse'],
                  proposed_train=q['train_sse'],proposed_max=q['max_error'],
                  before_sse=p['before_sse'],after_sse=a['sse'],after_odd_sse=a['odd_sse'],
                  before_n=len(state['id']),after_n=a['n_after'],min_eigen=a['min_eigen'],
                  reload_gap=a['reloaded_max_gap'],insert_gap=a['analytic_max_gap'],
                  input_sha256=p['start_sha'],output_sha256=a['output_sha']))
    def stats(block,mode):
        sel = [r for r in block if r['method']==mode]
        result = {k:sum(r[k] for r in sel) for k in ('object','has_near','near_top3','old_ok',
                     'selected_ok','success','new','wrong_write','absent','unrecovered',
                     'protected','damaged','corrected')}
        result.update(n=len(sel),selection_miss=sum(r['has_near'] and not r['selected_ok'] for r in sel),
                      sse_decreased=sum(r['after_sse']<r['before_sse']-1e-12 for r in sel),
                      sse_down_wrong=sum(r['after_sse']<r['before_sse']-1e-12 and not r['success']
                                         for r in sel))
        return result
    stats_all = {key:{mode:stats(rows[:count*len(m.METHODS)],mode) for mode in m.METHODS}
                 for key,count in [('controls',12),('all',28)]}
    assert len(rows)==196
    def row(i):
        return rows[(i-1)*len(m.METHODS)+m.METHODS.index('guard')]
    first = [row(i) for i in range(1,13)]
    g,j = (stats_all['all'][k] for k in ('guard','joint'))
    agreement = sum((k['outputs']['guard']['decision']['action'],k['outputs']['guard']['decision']['index'])
                     ==(k['outputs']['screen']['decision']['action'],k['outputs']['screen']['decision']['index'])
                     for k in packets.values())
    a,b = PAIRS
    def alias(left,right):
        return render(CAM,make([ANCHOR,right,left],dtype='f8'),.2)
    gap = float(abs(alias(a,b)-alias(tag(a,d=52),tag(b,d=76))).max())
    summary = dict(stats=stats_all,guard_screen_same_action_index=agreement,
        guard_screen_same_file=sum(p['outputs']['guard']['output_sha']==p['outputs']['screen']['output_sha']
                                   for p in packets.values()),
        max_solver_error=max(a['solver_max'] for a in stages),
        max_probe_error=max(a['probe_max'] for a in stages),
        alias64_abs_max=gap,alias32_abs_max=float(abs(inputs[-2][1]-inputs[-1][1]).max()),
        birth=any(a['success'] and a['action']=='birth' for a in first),
        replace_far=any(a['success'] and a['corrected'] and a['old_d_error']>4 for a in first),
        reorder=bool(row(6)['success'] and row(6)['order_before']!=row(6)['order_proposed']),
        no_false_null=all(not row(i)['new'] for i in (15,16,24)),
        swapped_wrong=bool(row(28)['wrong_write']),
        protection_without_cost=g['wrong_write']<j['wrong_write'] and g['success']>=j['success'],
        predictions_sha256=sha(file))
    dest.mkdir(exist_ok=False,parents=True)
    dump(dest/'stages.csv',stages)
    dump(dest/'trials.csv',rows)
    save(dest/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('开启断言')
    if len(sys.argv)==3 and sys.argv[1]=='predict':
        lock(Path(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=='score':
        score(*map(Path,sys.argv[2:]))
    elif len(sys.argv)==3 and sys.argv[1]=='all':
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            dest = Path(tmp)/'synthetic'
            lock(dest)
            score(dest,Path(sys.argv[2]))
    else:
        raise SystemExit('predict NEW_LOCAL | score LOCAL NEW_TABLE | all NEW_TABLE')
