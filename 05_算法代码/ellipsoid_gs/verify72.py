"""E072. 人工判界及封存复核，无扫描入口。"""
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
from probe72 import A, ARMS, design, fuse, report, decide, require


def test():
    gate = np.full((33,161), .5)
    gate[::2] = .75
    gate[32] = 1.
    gate[:,160] = 1.
    good = np.ones_like(gate, bool)
    counts, candidates, picked, hit = design(good, gate)
    require(len(candidates) == 20 and (counts == 128).all() and hit.sum() == 256, 'edge')
    require(not hit[:,160].any() and not hit[32].any() and not hit[gate == .5].any(), 'strict')
    gate[0,0] = .5
    require(len(design(good,gate)[1]) == 19, '127')
    gate[0,0] = .75
    u = np.array([64.,320.])
    x = np.array([128.,64.])
    w = np.array([.75,.75])
    b = w*u+(1-w)*x
    response = (1/fuse(1/u,w,w,x+A,1.)-1/fuse(1/u,w,w,x-A,1.))/(2*A)
    require(np.allclose(response, w*u**2/(b*b-((1-w)*A)**2), atol=1.e-12, rtol=0.)
            and response[0] < .5 and response[1] > 1., 'F')
    print('synthetic control', response)
    # 真正跟随注入，却因已有负偏移而触发 P 相对 d0 的反证。
    temp = Path(__file__).resolve().parents[2]/'local/e72'
    temp.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=temp) as folder:
        root = Path(folder)
        raw = np.full_like(gate, 100.)
        p, m = raw+A*hit, raw-A*hit
        np.savez(root/'weights.npz', stereo=raw, raw=raw, good=good, gate=gate, hit=hit, P=p, M=m)
        alpha = np.ones_like(gate)
        for key in ARMS:
            (root/key).mkdir()
            target = {'P':p,'M':m}.get(key,raw)
            np.savez(root/key/'final_view.npz', z=1/(target-.6), alpha=alpha)
        for key,target in [('F',raw),('FP',p),('FM',m)]:
            np.savez(root/(key+'.npz'),z=fuse(1/(raw-.6),alpha,gate,target,1.),alpha=alpha)
        summary = decide(json.loads(json.dumps(report(root,1.))))['positive']
        require(summary['prediction']=='refuted' and summary['following'], 'prediction vs response')


def verify(run):
    from train import files, sha, ROOT
    def load(name):
        return json.loads((run/name).read_text('utf8'))
    lock = load('predictions.json')
    cfg = lock['config']
    require(cfg == load('settings.json') and files(run) == lock['files'], 'files')
    require(all(sha(ROOT/k)==v for k,v in cfg['code'].items()), 'source')
    for key in ARMS:
        stats = load(key+'/stats.json')
        require(stats['method'] == ('D' if key=='D' else 'G') and
                [r['step'] for r in stats['changes']] == [40,80] and
                stats['trace'][-1][0] == 120, 'training')
        print(key, stats['phases']['final']['shape']['count'],
              round(stats['training_and_io_seconds'],2), round(stats['max_reserved']/2**20,2))
    k = cfg['camera']
    data = report(run, k['fx']*k['base'])
    require(data == load('checks.json') and cfg['n'] == data['injected'], 'replay')
    print('forecast', sha(run/'predictions.json'), decide(data))


if __name__ == '__main__':
    test()
    if len(sys.argv) == 2:
        verify(Path(sys.argv[1]))
    elif len(sys.argv) > 2:
        raise SystemExit('verify72.py [RUN]')
