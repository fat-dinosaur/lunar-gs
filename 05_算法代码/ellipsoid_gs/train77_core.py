"""E077. Frozen CPU selection and comparison of complete restarts. No survey inputs."""
from pathlib import Path
import random
import shutil
import sys
import time

import train76_core as c
from train76_core import need, arrays, read, load, write, pack, sha, files
import numpy as np
import visibility77 as vis

HOME = c.EX/'reviews/R383'
R380 = c.EX/'reviews/R380'
E76 = c.REC/'E076/predictions.json'
FAMILIES = ('plane','thin')
POLICIES = ('legacy','local3','stable','joint')
ROLES = ('keep','volume','window') + tuple(a+'_'+b for a in FAMILIES for b in POLICIES)
ORDER = ('keepA','keepB','plane_joint','plane_stable','thin_joint','thin_stable')


def fingerprints():
    base = c.inputs()
    need(sha(E76)=='4eb2b8025d7311399e59fa8e934b167389b05387454c4903c7a5c68cd6285e4e'
         and load(E76)['config']['code']==base['code'],'E076 sources')
    more = [c.HERE/name for name in ('train77.py','train77_core.py','verify77.py','visibility77.py')]
    more += [HOME/'PLAN.md',E76,c.HOME/'cpu.json',c.EX/'protocols/E077.json',
             c.EX/'protocols/E077_遮挡冲突.md']
    more += [R380/name for name in ('results.json','inputs.json','frozen.py','FREEZE.md')]
    base['code'].update({p.relative_to(c.ROOT).as_posix():sha(p) for p in more})
    need(sha(R380/'results.json')=='43536925c2e0cfafb4147c4c159fac1f654d543ec1b31db83a47fde0676ccf1f'
         and vis.BUDGET==4096 and vis.EPS==1.e-10 and vis.GATE==.5,'R380 configuration')
    return base


def copy(src, dst):
    with src.open('rb') as i, dst.open('xb') as o:
        shutil.copyfileobj(i,o)
    need(sha(src)==sha(dst),'copy changed')


def equal(a,b):
    return a.keys()==b.keys() and all(x.dtype==b[k].dtype and np.array_equal(x,b[k]) for k,x in a.items())


def checked(root, key):
    name = key+'.json'
    need(sha(root/name)==sha(HOME/name),'unlocked stage '+key)
    obj = load(root/name)
    need(all(sha(root/p)==h for p,h in obj['files'].items()),'changed stage '+key)
    cfg = load(root/'cpu.json')['config']
    need(all(cfg[k]==v for k,v in fingerprints().items()),'program change')
    return obj


def excess(k,src,dst,d):
    def invalid(field):
        return np.column_stack(c.bounds(c.rc.project(k,field)[0],np.log(field['scale'].astype(float))))
    a,b = invalid(src),invalid(dst)
    return {key:x.sum(0).tolist() for key,x in (
        ('source',a),('current',b),('new',b&~a),('moved',b&(d!=0)[:,None]))}


def losses(old,new,moving):
    base = c.visible(old) & ~moving
    lost = base & ~c.visible(new)
    return dict(static_old=int(base.sum()),lost=int(lost.sum()),gained=int((~c.visible(old)&c.visible(new)).sum()),
                lost_per_eye=((new<.5)&base[:,None]).sum(0).tolist(),
                moved_invisible=int((moving&~c.visible(new)).sum()),
                min_moved=float(new[moving].min()) if moving.any() else None)


def help_test(s,stable,joint):
    """Conditional necessity among joint additions. Use the original exact gate and near-tie replay."""
    ids = s.source['id'][s.idx]
    def assess(mask):
        shares = s.values(mask)
        failed = np.flatnonzero(mask)[(shares<.5).any(1)]
        return dict(failed=ids[failed].tolist(), minimum=float(shares.min()) if mask.any() else None)
    add = joint & ~stable
    details = []
    for i in np.flatnonzero(add):
        only = np.arange(len(add))==i
        details.append(dict(id=int(ids[i]),alone=assess(only),with_stable=assess(stable|only),
                            without=assess(joint&~only)))
    links = {(r['id'],j) for r in details for j in r['without']['failed']}
    return dict(added=details,removed=ids[stable&~joint].tolist(),
                mutual=sorted([i,j] for i,j in links if i<j and (j,i) in links))


def inspect_inputs(photo,old,run):
    cfg = fingerprints()
    lock = load(E76)
    allow = load(R380/'inputs.json')
    allow.update(cfg['source'])
    for name,h in allow.items():
        need(h==lock['files'][name]==sha(old/name),'E076 '+name)
    need(sha(old/'cpu.json')==sha(c.HOME/'cpu.json'),'CPU source')
    need(sha(run/'results.json')==sha(R380/'results.json'),'R380 summary')
    report = load(R380/'results.json')
    need(sha(R380/'inputs.json')==report['input_sha256'] and report['kernels']==c.N,'R380 inputs')
    pinned = {'results.json':sha(run/'results.json')}
    for a,row in report['arms'].items():
        pinned[a+'/proof.npz'] = row['proof_sha256']
        if a in FAMILIES:
            for p in POLICIES:
                pinned[a+'/'+p+'.npz'] = row['results'][p]['sha256']
    need(set(report['arms'])==set(c.CPU) and all(sha(run/p)==h for p,h in pinned.items()),'R380 proofs')
    k = c.Rig(**load(old/'camera.json')['camera'])
    _,masks,ok = c.photos(photo,k,cfg['photo'])
    parent = lock['config']
    need(parent['camera']==vars(k) and parent['loss_mask']==ok.sum((1,2)).tolist()
         and parent['mask']==masks.sum((1,2)).tolist() and parent['seed']==c.SEED,'training source')
    cfg.update(camera=vars(k),mask=parent['mask'],loss_mask=parent['loss_mask'],seed=c.SEED,steps=30,
               roles=list(ROLES),r380=pinned,e076=allow,backend=parent['backend'],
               budget=vis.BUDGET,gate=vis.GATE,eps=vis.EPS)
    return cfg,report,k


def cpu(photo,old,run,out):
    # R380 driver disables CUDA on import. This subcommand runs in a CPU-only process.
    sys.path.insert(0,str(R380))
    import frozen as f
    t0 = time.perf_counter()
    cfg,report,k = inspect_inputs(photo,old,run)
    f.verify_files(old)
    src = read(old/'base.npz')
    need(c.validate(src)==c.N,'kernel count')
    out.mkdir(parents=True,exist_ok=False)
    for name in cfg['source']:
        copy(old/name,out/name)
    before = c.visibility(c.rc.views(k,src))
    need(int(c.visible(before).sum())==report['old_visible'],'old visibility')
    summaries,checks = {},{}
    for a in c.CPU:
        start = time.perf_counter()
        row = report['arms'][a]
        proof = arrays(run/a/'proof.npz')
        step,reason,legacy,after,prior = f.inputs(old/'cpu'/a,a,before)
        idx = np.flatnonzero(step)
        idx = idx[np.argsort(src['id'][idx])]
        need(np.array_equal(idx,proof['index']) and np.array_equal(step,proof['proposed']),'candidate ID')
        counts = {}
        for p in POLICIES:
            m = proof[p]
            need(m.shape==idx.shape and m.dtype==bool and int(m.sum())==row['results'][p]['moves']
                 and (proof[p+'_share'][idx[m]]>=.5).all(),'selection certificate')
            counts[p] = int(m.sum())
        need(np.array_equal(idx[proof['legacy']],idx[legacy[idx]!=0])
             and np.array_equal(legacy[legacy!=0],step[legacy!=0])
             and np.array_equal(after,proof['legacy_share']),'legacy')
        checks[a] = dict(counts=counts,proof=row['proof_sha256'])
        if a not in FAMILIES and a not in ROLES:
            continue
        methods = ('legacy',)
        if a in FAMILIES:
            s = vis.Selector(k,src,step)
            masks,history,stats = s.solve(vis.BUDGET)
            need(np.array_equal(idx,s.idx) and all(np.array_equal(proof[p],masks[p]) for p in POLICIES),
                 'policy mismatch')
            table = row['table']
            for key in ('upper','bound_waves','candidates','edges','guaranteed','nonzeros','fallbacks'):
                need(stats[key]==table[key],'selection bound '+key)
            small = f.recheck_small(s,masks['joint'],stats)
            rounds,cascade = f.replay(s,history,reason,masks,legacy,proof['stable_share'])
            need(small==table['recheck'] and rounds==row['rounds'] and cascade==row['cascade'],'history')
            checks[a].update(rounds=rounds,search=stats,enumerated=small,
                             open_blocks=sum(x[2]<x[3] for x in stats['search']),
                             help=help_test(s,masks['stable'],masks['joint']))
            methods = POLICIES
        for p in methods:
            name = a+'_'+p if a in FAMILIES else a
            folder = out/'cpu'/name
            folder.mkdir(parents=True)
            d = s.delta(masks[p]) if a in FAMILIES else legacy
            state = c.rc.transport(k,src,d)
            if p=='legacy':
                need(np.array_equal(d,legacy) and equal(state,prior),'legacy field')
            if a in FAMILIES:
                need(equal(state,read(run/a/(p+'.npz'))),'R380 field')
            pack(folder/'state.npz',**state)
            state2 = read(folder/'state.npz')
            need(equal(state,state2),'CPU read')
            actual = c.visibility(c.rc.views(k,state2))
            moving = d!=0
            need(np.array_equal(actual,proof[p+'_share']) and (actual[moving]>=.5).all(),'stereo visibility')
            pack(folder/'visibility.npz',before=before,after=actual)
            pack(folder/'decision.npz',delta=d,proposed=step,reason=reason)
            g = c.movement(k,src,state2,d)
            limits = excess(k,src,state2,d)
            summaries[name] = dict(moved=int(moving.sum()),geometry=g,physical=limits,
                                   visibility=losses(before,actual,moving))
            need(g['moved']==counts[p] and summaries[name]['visibility']['lost']==row['results'][p]['lost'],
                 'movement or static loss')
            print(name,counts[p],flush=True)
        checks[a]['seconds'] = time.perf_counter()-start
    need(set(summaries)==set(ROLES) and cfg==inspect_inputs(photo,old,run)[0],'inputs drift')
    failed = [a for a,r in summaries.items() if any(r['physical']['moved']+r['physical']['new'])]
    write(out/'cpu.json',dict(config=cfg,files=files(out),arms=summaries,failed=failed,checks=checks,
                              seconds=time.perf_counter()-t0))
    need(not failed,'new physical bound failure')


def state_files(root,role):
    return [root/'cpu'/role/'state.npz', root/'ready'/(role+'.npz')]+[
        root/role/('init'+s+'.npz') for s in ('','_reload','_view','_right','_native_view','_native_right')]


def equivalent(root):
    answer = {}
    for role in ROLES:
        paths = state_files(root,role)
        match = next((other for other in answer if answer[other]==other and
                      all(equal(arrays(x),arrays(y)) for x,y in zip(paths,state_files(root,other),strict=True))),role)
        answer[role] = match
    return answer


def schedule(eq,moved):
    # keepB is never folded into keepA. Even a failed 100-kernel prediction does not cancel training.
    if not moved or all(eq[x]=='keep' for x in ORDER[2:]):
        return {},[]
    mapping = {'keepA':'keepA','keepB':'keepB'}
    first = {'keep':'keepA'}
    for x in ORDER[2:]:
        mapping[x] = first.setdefault(eq[x],x)
    runs = list(dict.fromkeys(mapping.values()))
    orders = []
    for b in range(8):
        draw = runs.copy()
        random.Random(77100+b).shuffle(draw)
        orders.append(draw)
    return mapping,orders
