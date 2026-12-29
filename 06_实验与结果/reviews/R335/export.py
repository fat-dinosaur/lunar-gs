"""Build a self-contained observer from local calibrated XYZ ellipsoid snapshots."""
import argparse
from base64 import b64encode
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2]/'local'
for k in ('OMP', 'NUMEXPR', 'OPENBLAS', 'MKL', 'BLIS'):
    os.environ[k+'_NUM_THREADS'] = '1'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['MPLCONFIGDIR'] = str(LOCAL/'fig335/mpl')
sys.path.insert(0, str(HERE))

import numpy as np
from PIL import Image
from field import CAMERA, collect, require

# Pinned E062 adaptive receipt. No original image or reference is required.
POLAR = {
    'init': ('f79d4d5f71bea36913aa0d5709844c036fce6dac3c7616dc8b1c1d63a90ad0c3',
             '28ab07c45bf65e327e35e3c48a61800025dd77c38af456328a8ae4b9f4fd4f9b'),
    'mid': ('99ee963639b23a9cde40c09cc6280ce2991f089854e70883130fdfdf8b8b3d91',
            '63ebf412d073c72b61198734c0db866a387e0fd0ec38f4ac1772387c3c1ac9bf'),
    'final': ('e43d17c3a89e6cc99d21fe423c6dca3544a0836ca43c28e56d82e03a88825fac',
              '5b8c49a464ca1f1068ceee68eed3be695f28edcec57a05335560fe920400a56f')}
LABELS = ('初始', '中期', '末期')


def verify(root, manifest):
    receipt = json.loads(manifest.read_text(encoding='utf-8'))
    for key, value in CAMERA.items():
        name = 'base' if key == 'baseline' else key
        require(abs(receipt['config']['camera'][name]-value) < 1e-9, key)
    for stem, hashes in POLAR.items():
        for suffix, target in zip(('.npz', '_view.npz'), hashes):
            name = stem+suffix
            require(target == receipt['files']['adaptive/'+name], name+' receipt')
            with (root/name).open('rb') as stream:
                require(file_digest(stream, 'sha256').hexdigest() == target, name+' mismatch')


def thumbnail(path, target):
    views = dict(width=480, height=144)
    with path.open('rb') as f:
        require(file_digest(f, 'sha256').hexdigest() == target, 'view changed')
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            for key, top in [('image', 1.), ('alpha', 1.), ('z', 12.)]:
                a = z[key]
                require(a.shape == (385, 1281) and np.isfinite(a).all() and
                        0 <= a.min() <= a.max() <= top, key+' range or shape')
                im = Image.fromarray(a).resize((views['width'], views['height']), Image.Resampling.BOX)
                raw = np.rint(np.asarray(im)*255/top).astype(np.uint8)
                views[key] = b64encode(raw.tobytes()).decode('ascii')
    return views


def build(opts):
    if opts.polar:
        require(opts.receipt and not opts.camera, 'POLAR needs --receipt and uses its own calibration')
        verify(opts.polar, opts.receipt)
        pack = collect([(label, opts.polar/(stem+'.npz')) for label, stem in zip(LABELS, POLAR)], 'polar')
        for f, (name, (sha, vsha)) in zip(pack['frames'], POLAR.items()):
            require(f['sha256'] == sha, 'field changed')
            f['view_sha256'] = vsha
            f['views'] = thumbnail(opts.polar/(name+'_view.npz'), vsha)
    elif opts.demo:
        pack = collect([(label, None) for label in LABELS], 'demo')
    else:
        require(1 <= len(opts.stage) <= 8, 'provide 1–8 named snapshots')
        labels = [v[0] for v in opts.stage]
        require(len(set(labels)) == len(labels) and all(s.strip() and len(s) <= 18 for s in labels),
                'short, distinct labels required')
        cam = CAMERA.copy()
        if opts.camera:
            cam = dict(zip(CAMERA, opts.camera))
            require(np.isfinite(opts.camera).all() and min(cam[k] for k in
                    ('width', 'height', 'fx', 'fy', 'baseline')) > 0, 'invalid camera')
        pack = collect(opts.stage, 'model', cam)
    return pack


def dumps(obj, indent=None):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=indent, separators=(',', ':'))


def write(pack, folder, check=False):
    from plate import comparison
    html = (HERE/'viewer.html.in').read_text(encoding='utf-8')
    js = (HERE/'viewer.js').read_text(encoding='utf-8')
    raw = dumps(pack).replace('<', '\\u003c')
    html = html.replace('__LOGIC__', js).replace('__DATA__', raw)
    summary = {k: pack[k] for k in ('kind', 'camera', 'focus')}
    summary['frames'] = []
    for f in pack['frames']:
        s = {k: v for k, v in f.items() if k not in ('views', 'wide', 'items', 'near', 'omitted')}
        for name in ('near', 'wide'):
            s[name+'_count'] = len(f[name])
            s[name+'_id_sha256'] = sha256(dumps(f[name]).encode()).hexdigest()
        summary['frames'].append(s)
    products = {'observer.html': html.encode(), 'comparison.png': comparison(pack),
                'summary.json': (dumps(summary, 2)+'\n').encode()}
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
    for name, content in products.items():
        dst = folder/name
        if check:
            require(dst.read_bytes() == content, 'differs: '+name)
        else:
            require(not dst.is_symlink(), 'unsafe output')
            dst.write_bytes(content)
        print(name, len(content), sha256(content).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--demo', action='store_true')
    group.add_argument('--polar', type=Path, help='E062 adaptive folder with fields and left views')
    group.add_argument('--stage', action='append', nargs=2, metavar=('LABEL', 'NPZ'))
    parser.add_argument('--receipt', type=Path, help='E062 predictions.json')
    parser.add_argument('--camera', nargs=7, type=float, metavar=('W','H','FX','FY','CX','CY','BASE_M'))
    parser.add_argument('--out', type=Path, required=True, help='subdirectory of local/')
    parser.add_argument('--check', action='store_true')
    opts = parser.parse_args()
    require(opts.out.resolve().is_relative_to(LOCAL.resolve()) and opts.out.resolve() != LOCAL.resolve(),
            'use a dedicated local/ subdirectory')
    require(opts.stage or not opts.camera, '--camera is for --stage')
    require(opts.polar or not opts.receipt, '--receipt is for --polar')
    pack = build(opts)
    write(pack, opts.out, opts.check)


if __name__ == '__main__':
    main()
