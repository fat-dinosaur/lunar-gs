"""R374 封存后的 CPU 解释检查。只读训练产物，不改原预测，不引入新候选。"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/'05_算法代码/ellipsoid_gs'))
import train76_core as c
import numpy as np


def rollback(k, src, folder):
    d = c.arrays(folder/'decision.npz')
    v = c.arrays(folder/'visibility.npz')
    start = np.isin(d['reason'],('post_occluded','cascade','move'))
    active = start.copy()
    rounds = []
    declined = np.zeros_like(active)
    cascade = np.zeros_like(active)
    for j in range(3):
        if not active.any():
            break
        trial = np.where(active,d['proposed'],0.)
        candidate = c.rc.transport(k,src,trial)
        vis = c.visibility(c.rc.views(k,candidate))
        bad = active[:,None] & (vis<.5)
        lost = bad.any(1)
        rounds.append(dict(tried=int(active.sum()),left=int(bad[:,0].sum()),
                           right=int(bad[:,1].sum()),both=int(bad.all(1).sum()),lost=int(lost.sum())))
        if not lost.any():
            break
        declined |= lost
        active &= ~lost
        if j==2:
            cascade = active.copy()
            active[:] = False
    for mask, reason in [(declined,'post_occluded'),(cascade,'cascade'),(active,'move')]:
        c.need(np.array_equal(mask,d['reason']==reason),'rollback '+reason)
    c.need(np.array_equal(d['delta'],np.where(active,d['proposed'],0.)), 'rollback delta')
    c.need(np.array_equal(v['after'],vis if active.any() else v['before']),'last visibility')
    return dict(proposals=int(start.sum()),rounds=rounds,cascade=int(cascade.sum()),
                retained=int(active.sum()))


def audit(root):
    lock = c.REC/'E076/predictions.json'
    c.need(c.sha(root/'predictions.json')==c.sha(lock),'seal')
    doc = c.load(lock)
    c.need(doc['config']['variant']=='raw' and
           all(c.sha(root/key)==h for key,h in doc['files'].items()),'files')
    c.need(all(c.sha(c.ROOT/k)==h for k,h in doc['config']['code'].items()),'code')
    k = c.Rig(**doc['config']['camera'])
    src = c.read(root/'base.npz')
    out = {}
    for arm in c.ARMS:
        key = 'volume' if arm=='repeat' else arm
        p = root/arm
        stats = c.load(p/'stats.json')
        first,last = [stats['phases'][t] for t in ('init','final')]
        base = root/'cpu'/key
        native = c.arrays(p/'trace.npz')
        c.need(all(np.array_equal(native[b][0],c.arrays(root/'ready'/(arm+'.npz'))[b]) and
                   np.array_equal(native[b][-1],c.arrays(p/'end.npz')[b]) for b in c.PARAMS),
               'start and end parameters')
        h = c.arrays(p/'history.npz')
        c.need(all(h[b+'_step'].item()==30 for b in c.PARAMS),'Adam')
        for label in ('init','final'):
            stage = c.arrays(p/(label+'_project.npz'))
            ref,_ = c.geometry(k,c.read(p/(label+'.npz')))
            c.need(all(np.array_equal(stage[key],v) for key,v in ref.items()), 'joint projection')
        out[arm] = dict(rollback=rollback(k,src,base) if arm!='repeat' else 'same CPU start as volume',
                        init_seconds=first['seconds'], training_seconds=stats['training_and_io_seconds'],
                        seed=stats['seed'], first_loss=stats['trace'][0][1], last_loss=stats['trace'][-1][1],
                        post_training=last['from_init'], reencoded=first['reencoding'],
                        reload_depth_mm={key:[v['z_mm'] for v in row['reload']]
                                         for key,row in [('init',first),('final',last)]})
        print(arm,'checked',file=sys.stderr,flush=True)
    return dict(seal=c.sha(lock), files=len(doc['files']), arms=out)


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('rollback.py RUN')
    print(json.dumps(audit(Path(sys.argv[1])),allow_nan=False,sort_keys=True,indent=1))
