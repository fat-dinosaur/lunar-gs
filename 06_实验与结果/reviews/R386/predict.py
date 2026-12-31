"""预测进程仅读 inputs，接受重新生成的同一个盲构造集。"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from common import CAM, BOUNDS, SCENES, alg, frames, sha, save, export, peak, source


def predict(inputs, out):
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    lock = dict(source=source(), fields={})
    elapsed = []
    for key in SCENES:
        folder = out/key
        folder.mkdir()
        inp = inputs/(key+'.npz')
        photos, before = frames(inp)
        variants, info = alg.compare(CAM, photos, before, bounds=BOUNDS)
        elapsed.append(info.pop('seconds'))
        names = {}
        traces = {}
        for method, (state, trail) in variants.items():
            dest = folder/(method+'.npz')
            export(dest, state)
            names[method] = sha(dest)
            traces[method] = trail
        log = folder/'trace.npz'
        text = json.dumps(dict(info=info, arms=traces), allow_nan=False, sort_keys=True)
        with log.open('xb') as f:
            np.savez(f, raw=np.frombuffer(text.encode(), dtype='u1'))
        lock['fields'][key] = dict(input=sha(inp), outputs=names, trace=sha(log))
    save(out/'predictions.json', lock)
    save(out/'usage.json', dict(stages=np.sum(elapsed, axis=0).tolist(),
         seconds=time.perf_counter()-start, peak_bytes=peak()))
    print(len(SCENES), 'synthetic pairs,', len(alg.ARMS), 'arms, lock:', sha(out/'predictions.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    predict(args.inputs, args.out)
