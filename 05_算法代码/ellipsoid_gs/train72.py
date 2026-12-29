"""E072. 五次完整拟合，仅替换左眼监督张量；不调用评分器。"""
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from train import ROOT, HERE, REC, need, sha, save, files, tensor, cameras, create, load_graphdeco
from train69 import train69, build_weights, sources as sources69
from train70 import acquire
from probe72 import A, ARMS, SIGNS, design, fuse, report, decide


def sources():
    s = sources69()
    protocols = REC.parent/'protocols'
    terrain = HERE.parent/'terrain_splat/src/terrain_splat'
    for f in (HERE/'train70.py', HERE/'train72.py', HERE/'probe72.py', HERE/'verify72.py',
              REC/'E042/predictions.json', protocols/'E072.json', protocols/'E072_干预观测先验.md',
              *[terrain/name for name in ('__init__.py','surfel.py','tangent.py','consensus.py')]):
        s[f.relative_to(ROOT).as_posix()] = sha(f)
    return s


def main(inp, out):
    need(not out.exists(), 'new run')
    code = sources()
    torch.manual_seed(62)
    np.random.seed(62)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    gs = load_graphdeco()
    k, d, images, ok, support = acquire(inp, 'A_30')
    initial = create(k, d, images[0])
    cam = cameras(k, gs)
    weights = build_weights(tensor(d), tensor(ok), tensor(images), support)
    raw, good, gate, uniform, permuted = [t.cpu().numpy() for t in weights]
    _, candidates, chosen, hit = design(good, gate)
    targets = {m:raw+np.float32(SIGNS[m]*A)*hit for m in ('P','M')}
    out.mkdir(parents=True)
    cfg = dict(camera=vars(k), method=list(ARMS), inputs=sha(inp), code=code,
               numpy=np.__version__, torch=torch.__version__, opencv=cv2.__version__,
               device=torch.cuda.get_device_name(), seed=62, select_seed=72, signs=SIGNS,
               delta_px=A, candidates=len(candidates), chosen=len(chosen), n=int(hit.sum()))
    save(out/'settings.json', cfg)
    np.savez(out/'weights.npz', stereo=d, raw=raw, good=good, gate=gate, uniform=uniform,
             permuted=permuted, hit=hit, **targets)
    print('selection', len(candidates), len(chosen), cfg['n'], flush=True)
    for key in ARMS:
        torch.manual_seed(62)
        np.random.seed(62)
        target = tensor(targets[key]) if key in targets else weights[0]
        need(torch.equal(target-weights[0], SIGNS[key]*A*tensor(hit)), 'target change')
        train69(k, initial, cam, images, ok, support, 'D' if key == 'D' else 'G', out/key,
                (target, *weights[1:]))
        need(all(np.array_equal(a, t.cpu().numpy()) for a,t in
                 zip((raw,good,gate,uniform,permuted), weights, strict=True)), 'weight drift')
        need(np.array_equal(target.cpu().numpy(), targets.get(key, raw)), 'target drift')
        print('done', key, flush=True)
    fb = k.fx*k.base
    with np.load(out/'D/final_view.npz', allow_pickle=False) as v:
        for name,x in [('F',raw), ('FP',targets['P']), ('FM',targets['M'])]:
            np.savez(out/(name+'.npz'), z=fuse(v['z'],v['alpha'],gate,x,fb),
                     alpha=v['alpha'], image=v['image'])
    checks = report(out, fb)
    print('controls', decide(checks), flush=True)
    save(out/'checks.json', checks)
    table = files(out)
    for suffix in ('.npz','_view.npz','_right.npz'):
        need(len({table[key+'/init'+suffix] for key in ARMS}) == 1, 'different start')
    need(code == sources() and sha(inp) == cfg['inputs'], 'training sources')
    save(out/'predictions.json', dict(config=cfg, files=table))
    print('sealed', len(table), sha(out/'predictions.json'), flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('train72.py INPUT_A30_NPZ NEW_RUN')
    main(*map(Path, sys.argv[1:]))
