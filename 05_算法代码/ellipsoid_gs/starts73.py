"""E073 只读核对 R354 三套根，先封存起点，再封存三步全部场与视图。"""
from pathlib import Path
import sys
import shutil
import numpy as np
from train import REC, ROOT, HERE, sha, load, save, need, files, source
from field import covariance, read
from starts66 import verify_roots

ARMS = ('zer', 'filter', 'global')
FRONT = REC.parent/'reviews/R354'
HOME = REC/'E073'
VERSION = 'd2896a32dd133286a50bd095e1badf1595f08417'


def sources():
    sources = source()
    for p in (HERE/'starts73.py', HERE/'starts66.py', FRONT/'sgzer.py', FRONT/'PLAN.md',
              FRONT/'results.json', FRONT/'audit.py', FRONT.parent/'R329/birth.py',
              FRONT.parent/'R352/results.json', REC.parent/'protocols/E073_重锁.md',
              REC.parent/'protocols/E073.json'):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    return sources


def starts(folder, dest):
    report = load(FRONT/'results.json')
    photo = load(REC/'E044/predictions.json')['views']['A_30']['input_sha256']
    need(report['source_sha256'] == photo, 'pair')
    for key, h in report['r352_sha256'].items():
        need(load(FRONT.parent/'R352/results.json')[key]['sha256'] == h, 'ancestor')
    meta = dict(source=photo, frontend=VERSION, code=sources(), files={}, rows={}, duplicates={})
    anchors = None
    dest.mkdir(parents=True, exist_ok=False)
    for name in ARMS:
        desc = report['fields'][name]
        path = folder/f'R354_{name}.npz'
        target = dest/(name+'.npz')
        need(sha(path) == desc['sha256'], 'source '+name)
        shutil.copyfile(path, target)
        need(sha(target) == desc['sha256'], 'copied '+name)
        with np.load(target, allow_pickle=False) as f:
            need(sorted(f.files) == sorted(['xyz','scale','quat','alpha','gray']), 'fields')
            a = dict(f)
        n = len(verify_roots(a))
        need(all(v.dtype == np.float32 for v in a.values()), 'dtype')
        need(n == desc['total'] == desc['hard_final']+desc['soft_final'], 'roots')
        need(np.linalg.eigvalsh(covariance(a['quat'],a['scale'])).min() > 0, 'SPD')
        x,y,z = a['xyz'].astype(float).T
        u = np.rint(2073.606492738691*(x/z)+640.2096481323242-625.3173359402946/z)
        v = np.rint(2073.606492738691*(y/z)+192.082389831543)
        dup = n-len(np.unique(np.column_stack([u,v]), axis=0))
        need(dup == desc['right_repeated'], 'right projection')
        hard = {k:x[:desc['hard_final']] for k,x in a.items()}
        if anchors is not None:
            need(all(np.array_equal(hard[k],anchors[k]) for k in a), 'different anchors')
        anchors = hard
        meta['files'][name], meta['rows'][name], meta['duplicates'][name] = sha(target), n, dup
    meta['common_hard'] = len(anchors['xyz'])
    save(dest/'starts.json', meta)
    print(meta['rows'], meta['duplicates'], meta['common_hard'], sha(dest/'starts.json'))


def seal(folder, run):
    start = folder/'starts.json'
    need(sha(start) == sha(HOME/'starts.json'), 'start digest')
    meta = load(start)
    need(meta['code'] == sources(), 'training code drift')
    need(not (run/'predictions.json').exists(), 'already sealed')
    cases = {}
    for name in ARMS:
        sub = run/name
        pred = load(sub/'predictions.json')
        cfg = pred['config']
        need(cfg == load(sub/'settings.json') and cfg['code'] == source()
             and cfg['method'] == ['adaptive'] and cfg['seed'] == 62
             and cfg['initial'] == sha(folder/(name+'.npz')) == meta['files'][name]
             and cfg['inputs'] == meta['source'] and pred['files'] == files(sub), 'lock '+name)
        p = sub/'adaptive'
        stats = load(p/'stats.json')
        need(stats['trace'][-1][0] == 120 and len(stats['changes']) == 2, 'steps')
        for phase in ('init','mid','final'):
            field = read(p/(phase+'.npz'))
            need(len(field['xyz']) == stats['phases'][phase]['shape']['count'], 'field')
            if phase == 'init':
                need(len(field['xyz']) == meta['rows'][name], 'initial')
            for view in ('view','right'):
                with np.load(p/f'{phase}_{view}.npz', allow_pickle=False) as image:
                    for key in ('image','alpha','z'):
                        need(image[key].shape == (385,1281) and np.isfinite(image[key]).all(), 'view')
        cases[name] = sha(sub/'predictions.json')
    lock = {p.relative_to(run).as_posix():sha(p) for p in sorted(run.rglob('*')) if p.is_file()}
    save(run/'predictions.json', dict(config=dict(code=meta['code']), starts=sha(start),
                                      cases=cases, files=lock))
    print(sha(run/'predictions.json'))


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('starts R354_DIR NEW_DIR | seal STARTS RUN')
    {'starts':starts,'seal':seal}[sys.argv[1]](*map(Path,sys.argv[2:]))
