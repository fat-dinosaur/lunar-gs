"""影像阶段。参数依次为原 POLAR 根、E059 run、新建的本地输出目录。"""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from surface import prepare, fit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = ROOT/'06_实验与结果/records'
PAIRS = [s+'_'+j for s in 'ABC' for j in ('30', '270')]
TOPS = tuple(range(80, 1100, 192))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def grid():
    y, x = np.mgrid[20:80:8, 404:1900:8]
    return y.ravel(), x.ravel()


def inputs(polar, old, key):
    path = polar/'run/inputs'/f'{key}.npz'
    assert sha(path) == read(REC/'E044/predictions.json')['views'][key]['input_sha256']
    with np.load(path, allow_pickle=False) as f:
        image = np.sqrt(np.stack([f['left'], f['right']]).astype('f4') / 4095.).astype(float)
        valid = np.stack([f['valid_left'], f['valid_right']]).astype(bool)
        fb = float(f['K'][0, 0]) * float(f['baseline_m'])
    assert image.shape == valid.shape == (2, 1216, 1936) and np.isfinite(image).all()
    station, lamp = key.split('_')
    meta = read(REC/'E059/predictions.json')['stations'][station]
    assert fb == meta['fb']
    tag = ('30', '270').index(lamp)
    dy, x = grid()
    y = np.concatenate([dy+top for top in TOPS])
    x = np.tile(x, len(TOPS))
    q = (dy[:, None]-16, grid()[1][:, None]+[0, 4])
    bands = []
    for top in TOPS:
        name = f'{station}_{top}.npz'
        assert sha(old/name) == meta['files'][name]
        with np.load(old/name, allow_pickle=False) as f:
            bands.append([f[f'{field}{tag}'][q] for field in 'dp'])
    d, pc = np.concatenate(bands, axis=1).astype(float)
    assert len(y) == 8976 and np.array_equal(np.isfinite(d), np.isfinite(pc))
    assert np.all(d[np.isfinite(d)] > 1)
    return image, valid, dict(fb=fb, x=x, y=y, d=d, pc=pc)


def run(polar, old, dest):
    dest.mkdir(parents=True, exist_ok=False)
    files = {}
    for key in PAIRS:
        t = time.perf_counter()
        img, valid, out = inputs(polar, old, key)
        init = out['d']
        rows, cols = np.nonzero(np.isfinite(init))
        y, x = out['y'][rows], out['x'][rows]+4*cols
        assert valid[0, y, x].all()
        for i in range(0, len(y), 256):
            s = slice(i, i+256)
            idx = rows[s], cols[s]
            patch = prepare(img, valid, y[s], x[s], init[idx])
            for dim, prefix in [(3, 'P'), (6, 'Q')]:
                result = fit(patch, dim)
                for k, data in result.items():
                    name = prefix+k
                    if name not in out:
                        shape = init.shape + data.shape[1:]
                        out[name] = np.full(shape, np.nan if data.dtype.kind == 'f' else 0,
                                            dtype=data.dtype)
                    out[name][idx] = data
        assert np.array_equal(out['Pskip'], out['Qskip'])
        assert np.array_equal(out['Pstart'], out['Qstart'], equal_nan=True)
        name = key+'.npz'
        np.savez(dest/name, **out)
        files[name] = sha(dest/name)
        print(key, len(y), round(time.perf_counter()-t, 2), 's', flush=True)
        del img, valid, patch, out
    seal = dict(files=files, numpy=np.__version__,
                code={n: sha(HERE/n) for n in ('PLAN.md', 'surface.py', 'predict.py')})
    (dest/'seal.json').write_text(json.dumps(seal, indent=2, sort_keys=True)+'\n',
                                  encoding='utf-8', newline='\n')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('checks required')
    run(*map(Path, sys.argv[1:]))
