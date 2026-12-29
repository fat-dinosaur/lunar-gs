"""E072. 与 archive_adapter 同表口径，另支持没有训练场的 F 和封存的本次原始立体解。"""
from pathlib import Path
import shutil
import sys
import numpy as np

from archive_field import ROOT, HERE, REC, CHALLENGE, need, sha, save, load, read, write, manifest
from probe72 import ARMS, report, decide

HOME = REC/'E072'
PRIOR_TABLE = REC/'E069/trials.csv'
PHASES = {m+s:(m,p) for m in ARMS for p,s in (('mid','60'),('final',''))}
RENDERS = {k:m+'/'+p+'_view.npz' for k,(m,p) in PHASES.items()}
RENDERS.update({k:k+'.npz' for k in ('F','FP','FM')})
LAYERS = ('main','fine','coarse','q','outside','x4','x4f','main_hit','main_rest','fine_hit','fine_rest')
COUNTS = ('n','answered','fail','missing')
VALUES = ('capped_mm','complete_mae_mm','conditional_mae_mm','conditional_p95_mm')
VERSION = dict(registration='17c62b76', implementation='8c596598', frozen='17137f46',
               assessment='R333', scope='T11_A_30', stereo='sealed training SGBM before gate')


def seal(run=None):
    obj = load(HOME/'predictions.json')
    cfg, hashes = obj['config'], obj['files']
    need(sha(HOME/'checks.json') == hashes['checks.json'], 'changed controls')
    need(all(sha(ROOT/k)==h for k,h in cfg['code'].items()), 'source mismatch')
    if run is not None:
        need(sha(run/'predictions.json') == sha(HOME/'predictions.json'), 'batch mismatch')
        need(all(sha(run/k)==h for k,h in hashes.items()), 'missing or changed prediction')
        camera = cfg['camera']
        need(report(run, camera['fx']*camera['base']) == load(HOME/'checks.json'), 'controls')
    return {k:hashes[v] for k,v in RENDERS.items()}


def score(polar, run, output):
    """仅从 POLAR 取 A_30 输入和封存后 A 参考。不加载其他预测文件。"""
    need(not output.exists(), 'new scores only')
    hashes = seal(run)
    sys.path.insert(0, str(CHALLENGE))
    import score333 as evaluator
    from geometry333 import evaluate, validity, summary
    for key, path in RENDERS.items():
        evaluator.prediction(run/path, hashes[key])
    pair = evaluator.fields(polar/'run/inputs/A_30.npz', evaluator.INPUT,
                            ('left','right','valid_left','valid_right','K','baseline_m'))
    need(evaluator.INPUT == load(HOME/'predictions.json')['config']['inputs'], 'training pair')
    # assemble 只使用 CROP。这里放回的是裁剪前由全图计算、未掩去训练左边带的原始视差。
    stereo = np.full(evaluator.FULL, np.nan)
    with np.load(run/'weights.npz', allow_pickle=False) as a:
        stereo[evaluator.CROP] = a['stereo']
        hit = a['hit']
    ref = evaluator.fields(polar/'eval/A.npz', evaluator.REFERENCE, ('q','depth_m','disparity_px'))
    scene = evaluator.assemble(pair, {'disparity_px':stereo}, ref, evaluator.terrain())
    need(not (hit & ~scene.s).any(), 'injected invalid point')
    methods = {}
    for k in ('SGBM', *RENDERS):
        if k == 'SGBM':
            obj = evaluate(scene)
            z, states = scene.start, {'original':scene.s}
        else:
            frame = evaluator.prediction(run/RENDERS[k], hashes[k])
            obj = evaluate(scene, **frame)
            z = frame['z'].astype(float)
            _, states = validity(z, frame['alpha'], scene.fb)
        # 封存后补充解释表。固定主域和细层按训练时已选的地址拆账，不用于预言判定。
        err = abs(z-scene.z)
        for mode, valid in states.items():
            for band,win in scene.windows.items():
                main = scene.domains(win)['main']
                for name,mask in [('main',main),('fine',main & scene.fine)]:
                    entry = obj[mode]['depth'][band]
                    entry[name+'_hit'] = summary(err, valid, mask & hit)
                    entry[name+'_rest'] = summary(err, valid, mask & ~hit)
        methods[k] = obj
    save(output, dict(batch=sha(HOME/'predictions.json'), predictions=hashes, methods=methods,
                      reference=evaluator.REFERENCE, evaluator=code_hashes()))


def code_hashes():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in
            (HERE/'archive72.py', CHALLENGE/'geometry333.py', CHALLENGE/'score333.py',
             *(CHALLENGE.parent/'R278'/k for k in ('reader1.json','reader2.json','terrain278.py')))}


def rows(run, data):
    need(data['predictions']==seal(run) and data['batch']==sha(HOME/'predictions.json')
         and data['evaluator']==code_hashes(), 'scoring identity')
    need(data['reference']==load(REC/'E042/scores.json')['A']['reference_sha256'], 'reference')
    table = []
    for k in ('SGBM', *RENDERS):
        obj = data['methods'][k]
        field = {}
        if k in PHASES:
            method, phase = PHASES[k]
            log = load(run/method/'stats.json')
            stage = log['phases'][phase]
            shape = stage['shape']
            events = log['changes'][:1 if phase=='mid' else 2]
            field.update(count=shape['count'], variance_min=shape['min_variance'],
                         initial_count=log['phases']['init']['shape']['count'],
                         split=sum(c['split'] for c in events), pruned=sum(c['removed'] for c in events),
                         psnr_L=stage['photo'][0]['psnr'], psnr_R=stage['photo'][1]['psnr'],
                         reload_left_mm=1000*stage['reload']['0z'][1],
                         reload_right_mm=1000*stage['reload']['1z'][1])
        for mode in (('original',) if k=='SGBM' else ('positive','half')):
            for band,r in obj[mode]['depth'].items():
                row = dict(method=k, support=mode, band='row'+band, **field)
                parts = dict(r, fine=r['by_start']['fine'], coarse=r['by_start']['coarse'],
                             x4=r['x4']['main'], x4f=r['x4']['fine'])
                for group in LAYERS:
                    row.update({group+'_'+col:parts[group][col] for col in (*COUNTS,*VALUES)})
                table.append(row)
    return table


def conserve(a,b,c,p,q=None,r=None):
    q, r = q or p, r or p
    for attr in COUNTS:
        need(a[p+'_'+attr]+b[q+'_'+attr]==c[r+'_'+attr], 'count closure')
    cost = lambda obj,k: obj[k+'_n']*obj.get(k+'_capped_mm',0.)
    need(abs(cost(a,p)+cost(b,q)-cost(c,r)) < .0001, 'cost closure')


def summarize(table):
    seal()
    controls = decide(load(HOME/'checks.json'))
    lookup = {(r['method'],r['support'],r['band']):r for r in table}
    need(len(lookup)==len(table)==3*(2*len(RENDERS)+1), 'table size')
    # 跨批只核对原始全图立体解的各带全部公开计分量，不把旧解读入本次训练。
    baseline = [r for r in read(PRIOR_TABLE) if r['method']=='SGBM']
    need(len(baseline)==3, 'prior rows')
    for old in baseline:
        now = lookup['SGBM','original',old['band']]
        for key in LAYERS[:7]:
            for col in (*COUNTS,*VALUES):
                label = key+'_'+col
                need(now.get(label)==old.get(label), 'E069 SGBM closure '+label)
    cases = {}
    for k in ('SGBM', *RENDERS):
        modes = ('original',) if k=='SGBM' else ('positive','half')
        for mode in modes:
            a,b,c = [lookup[k,mode,'row'+band] for band in ('480','672','pooled')]
            for group in LAYERS:
                conserve(a,b,c,group)
                for row in (a,b,c):
                    n = row[group+'_n']
                    need(n==lookup['SGBM','original',row['band']][group+'_n'], 'common domain')
                    miss = row[group+'_missing']
                    need(0<=miss<=row[group+'_fail']<=n and n==miss+row[group+'_answered'], 'budget')
                    if n:
                        need(0<=row[group+'_capped_mm']<=1000.000001 and
                             (miss==0)==(group+'_complete_mae_mm' in row), 'loss')
                    if mode=='half':
                        need(row[group+'_answered']<=lookup[k,'positive',row['band']][group+'_answered'],
                             'coverage')
            for row in (a,b,c):
                for group in ('main','fine'):
                    conserve(row,row,row,group+'_hit',group+'_rest',group)
        row = lookup[k,modes[0],'rowpooled']
        out = {group+'_'+col:row.get(group+'_'+col) for group in LAYERS
               for col in ('n','missing','fail','capped_mm','complete_mae_mm')}
        if k!='SGBM':
            half = lookup[k,'half','rowpooled']
            out.update(half_answered=half['main_answered'],half_capped_mm=half['main_capped_mm'])
        if k in PHASES:
            need(row['variance_min']>0 and row['count']==row['initial_count']+row['split']-row['pruned'],
                 'field budget')
            out.update({p:row[p] for p in ('count','psnr_L','psnr_R')})
        cases[k] = out
    return dict(split='development', controls=controls, cases=cases, stereo_matches_E069=True)


def archive(run, scores, dest):
    table = rows(run, load(scores))
    dest.mkdir(parents=True)
    write(dest/'trials.csv', table)
    save(dest/'summary.json', summarize(read(dest/'trials.csv')))
    files = [ROOT/p for p in code_hashes()]
    files.extend((HOME/'checks.json', HOME/'predictions.json', PRIOR_TABLE, REC/'E042/scores.json',
                  HERE/'archive_field.py', CHALLENGE/'PLAN.md', HERE.parent/'local_plane/archive50.py',
                  *[HERE.parent/'stereo_gs'/p for p in ('archive49.py','lock49.py','score49.py')]))
    manifest('E072','observation',load(HOME/'predictions.json')['config']['code'],
             files, dest, len(table), VERSION)


def replay(dest):
    obj = summarize(read(HOME/'trials.csv'))
    need(obj == load(HOME/'summary.json'), 'public replay')
    dest.mkdir(parents=True)
    shutil.copyfile(HOME/'trials.csv', dest/'trials.csv')
    save(dest/'summary.json', obj)


if __name__ == '__main__':
    args = sys.argv[1:]
    if len(args)==2 and args[0]=='replay':
        replay(Path(args[1]))
    elif len(args)==4 and args[0] in ('score','archive'):
        (score if args[0]=='score' else archive)(*map(Path,args[1:]))
    else:
        raise SystemExit('score POLAR RUN OUTPUT | archive RUN SCORES NEW_DIR | replay NEW_DIR')
