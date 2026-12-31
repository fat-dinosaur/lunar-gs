"""Artificial-only. Inference process sees allowed inputs only."""
import sys
from pathlib import Path
from time import perf_counter
import hashlib
import json
import numpy as np
import psutil
from hard import HERE, CODE, L, field, reload, write
import permit81_birth as model


K = field.Rig(160,56,180.,180.,79.5,27.5,.36)
KEYS = [f'{i:02d}' for i in range(8)]


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def source():
    paths = [CODE/f for f in ('field.py','propose78.py','insert78.py','insert78_cache.py',
             'tile79.py','tile80.py','birth78.py','permit81.py','permit81_layers.py','permit81_birth.py')]
    paths += [HERE/f for f in ('hard.py','predict.py','blind/make.py','PLAN.md')]
    return {p.name:digest(p) for p in paths}


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def peak():
    p = psutil.Process().memory_info()
    return getattr(p,'peak_wset',p.rss)


def read_pair(path):
    with np.load(path,allow_pickle=False) as a:
        assert set(a.files)=={'images',*field.KEYS}
        return a['images'],{key:a[key] for key in field.KEYS}


def predict(inputs, out):
    out.mkdir(exist_ok=False)
    summary = dict(source=source(),files={})
    times = dict.fromkeys(model.ARMS,0.)
    for name in KEYS:
        path = inputs/(name+'.npz')
        obs, old = read_pair(path)
        records = {}
        for arm in model.ARMS:
            start = perf_counter()
            updated,log = model.insert(K,obs,old,limits=(48.,88.),method=arm)
            times[arm] += perf_counter()-start
            dest = out/(name+'_'+arm+'.npz')
            disk = reload(dest,updated)
            rec = out/(name+'_'+arm+'_log.npz')
            with rec.open('xb') as f:
                buf = json.dumps(log,sort_keys=True,allow_nan=False).encode()
                np.savez(f,trace=np.frombuffer(buf,dtype='u1'))
            records[arm] = [digest(dest),digest(rec)]
            if peak() >= 1.3*2**30:
                raise MemoryError('process budget')
        summary['files'][name] = dict(pair=digest(path),records=records)
    write(out/'predictions.json',summary)
    write(out/'cost.json',dict(seconds=times,peak_bytes=peak()))
    print('prediction lock',digest(out/'predictions.json'))


if __name__=='__main__':
    predict(*map(Path,sys.argv[1:]))
